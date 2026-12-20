"""キューから区間を一件ずつ取得して合成、エンコード、確定を行う。"""

import logging
import threading
import time

from .contract import FORMATS, ClaimedJob, ProviderError, ProviderMetrics, WorkWindow, elapsed_ms, now_ms
from .ports import AudioEncoder, JobStore, Provider, StoreUnavailable


PLAYBACK_ENCODE_SECONDS = 5
PLAYBACK_DELIVERY_SECONDS = 2
# 長いクライアント期限でも一件の待機を Novel の準備期限内に制限する。
PLAYBACK_REQUEST_SECONDS = 90
INTERACTIVE_SECONDS = 30


class Worker:
    """非プリエンプティブな単一区間ワーカー。"""

    def __init__(
        self, store: JobStore, provider: Provider, encoder: AudioEncoder, batch_seconds: int,
        *, remote_queue: bool = False,
    ):
        """外部キューがある場合のみ、小説再生に受付から応答までの待機枠を設ける。"""
        self.store = store
        self.provider = provider
        self._encoder = encoder
        self._batch_seconds = batch_seconds
        self._remote_queue = remote_queue
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._active_lock = threading.Lock()
        self._active = None
        self.thread = threading.Thread(target=self._loop, name="tts-worker")

    def notify(self) -> None:
        """新しい受付または停止に備えて待機中のワーカーを起こす。"""
        self._wake.set()

    def cancel_active(self, job_id: str) -> None:
        """DB が停止要求を確定した実行中の区間だけに通知する。"""
        with self._active_lock:
            if self._active and self._active[0] == job_id:
                self._active[1].set()

    def stop(self) -> None:
        """新しい派送を止め、現在の一区間に中断を通知する。待機は呼び出し元で行う。"""
        # 先に新しい取得を禁止し、同じロックで登録された実行中の区間へ中断を通知する。
        self._stop.set()
        with self._active_lock:
            if self._active:
                self._active[1].set()

        # 待機中のワーカーも起こし、次の待機周期を待たず終了判定に進ませる。
        self.notify()

    def close(self) -> None:
        """実行中の一区間を回収し、所有する供給元を停止する。"""
        self.stop()

        # 供給元を先に閉じると合成中のスレッドが資源を参照するため、先にワーカーを回収する。
        if self.thread.ident is not None:
            self.thread.join()
        self.provider.close()

    # 永続ストアまたはリースの喪失は合成の失敗扱いにせず、ワーカー自身を停止する。
    def _loop(self) -> None:
        try:
            self._dispatch()
        except StoreUnavailable:
            logging.error("TTS worker stopped because storage was unavailable")
            self.stop()

    # 停止まで一区間ずつ取得・実行する。実行中識別子の登録と解放は取消 API と同じロックで行う。
    def _dispatch(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()

            # 取得から中断信号の登録までの途中で、取消 API が実行中の区間を見失わないようにする。
            with self._active_lock:
                if self._stop.is_set():
                    break

                job = self.store.claim()
                if job is not None:
                    cancelled = threading.Event()
                    self._active = (job.job_id, cancelled)

            # 待機と合成はロックの外に置き、合成中も別スレッドから中断を伝えられるようにする。
            if job is None:
                self._wake.wait(0.2)
                continue

            try:
                self._run(job, cancelled)
            finally:
                with self._active_lock:
                    self._active = None

    # 取得済み一区間とその中断信号を受け、合成・形式変換を完了させる。
    # 音声または失敗と、その時点までの計測を保存する。ストア自体への書き込み失敗は上位に伝える。
    def _run(self, job: ClaimedJob, cancelled: threading.Event) -> None:
        # 永続化した要求期限を越えない範囲で優先度別の実行時間を設定し、以降は単調時計で測る。
        started_at = time.monotonic()
        seconds = (job.deadline_ms - now_ms()) / 1000
        request_deadline = started_at + seconds
        playback = job.consumer == "novel" and job.priority in (0, 1)
        if job.priority == 2:
            seconds = min(seconds, self._batch_seconds)
        elif playback and self._remote_queue:
            # 待機を含めた残り時間から変換と配信の余裕を引く。短い依頼では従来の実行枠を
            # 削らず、要求全体の期限を優先する。GPU の実行上限は供給元のポリシーで別に守る。
            available = min(seconds, PLAYBACK_REQUEST_SECONDS)
            queue_window = available - PLAYBACK_ENCODE_SECONDS - PLAYBACK_DELIVERY_SECONDS
            seconds = min(available, max(INTERACTIVE_SECONDS, queue_window))
        else:
            seconds = min(seconds, INTERACTIVE_SECONDS)
        window = WorkWindow(started_at + seconds, cancelled)
        metrics = ProviderMetrics()
        audio = error = adapter_ms = encode_ms = None

        # 供給元とエンコードの時間を分離し、途中で失敗しても経過時間を記録できるようにする。
        try:
            window.remaining()
            started = time.monotonic()
            try:
                raw = self.provider.synthesize(job, window, metrics)
            finally:
                adapter_ms = elapsed_ms(started)

            # 合成の期限を過ぎた音声は救済しない。小説再生では正常取得した PCM に限り、
            # 呼出側の残り時間内で Opus 変換に最低限の時間を確保する。LL とバッチの上限は維持する。
            window.remaining()
            started = time.monotonic()
            if playback:
                deadline = min(
                    request_deadline,
                    max(started_at + INTERACTIVE_SECONDS, started + PLAYBACK_ENCODE_SECONDS),
                )
                if self._remote_queue:
                    # 取得済みの PCM は同じ変換処理で最後まで使う。待機の残りを変換に回し、
                    # 配信の余裕を引いても短い要求の従来の変換期限は縮めない。
                    playback_deadline = min(request_deadline, started_at + PLAYBACK_REQUEST_SECONDS)
                    deadline = max(deadline, playback_deadline - PLAYBACK_DELIVERY_SECONDS)

                window = WorkWindow(deadline, cancelled)

            try:
                audio = self._encoder.encode(raw, FORMATS[job.consumer], job.speed_milli, window)
            finally:
                encode_ms = elapsed_ms(started)
        except ProviderError as failure:
            # ワーカー停止と区間上限を、利用者の取消や要求全体の期限切れと区別する。
            error = str(failure)
            if error == "cancelled" and self._stop.is_set():
                error = "worker_interrupted"
            elif error == "deadline_exceeded" and now_ms() < job.deadline_ms:
                error = "segment_timeout"
        except Exception:
            logging.error("Unexpected synthesis failure for job %s", job.job_id)
            error = "worker_error"

        # 実行の失敗を確定する処理と、ストア障害によりワーカーを止める処理を分ける。
        self.store.finish(job.job_id, audio, error, metrics, adapter_ms, encode_ms)
