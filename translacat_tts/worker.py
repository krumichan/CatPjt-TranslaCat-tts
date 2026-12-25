"""単一 GPU で合成し、受付・中断・音声の確定は区間ごとに管理する。"""

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace

from .contract import (
    FORMATS, MAX_PLAYBACK_ITEMS, MAX_PLAYBACK_TEXT, ClaimedJob, JobRequest, ProviderError,
    PlaybackMetrics, ProviderMetrics, WorkWindow, elapsed_ms,
    now_ms, validate_pcm,
)
from .novel_split import split_sentences
from .ports import AudioEncoder, JobStore, Provider, StoreUnavailable


PLAYBACK_ENCODE_SECONDS = 5
PLAYBACK_DELIVERY_SECONDS = 2
# 原文再生の待機を最大 180 秒とする。呼出元の短い期限、GPU 実行・LL・一括処理の上限は延長しない。
PLAYBACK_REQUEST_SECONDS = 180
INTERACTIVE_SECONDS = 30


@dataclass(frozen=True)
class PlaybackGroups:
    """Runpod と MySQL を併用し、一括受付と文ごとの状態管理を両立できる場合だけ注入する。"""

    submit: Callable[[list[tuple[str, JobRequest]], int], tuple[list[dict], bool]]
    claim: Callable[[tuple[str, ...]], tuple[ClaimedJob, ...]]


@dataclass(frozen=True)
class _Conversion:
    """照会用の ID と取消用のイベントを各文の変換終了まで維持する。"""

    job: ClaimedJob
    raw: bytes
    window: WorkWindow
    metrics: ProviderMetrics
    adapter_ms: int
    received: float | None = None


@dataclass(frozen=True)
class _Encoded:
    """変換を終えた単一の音声。公開前に取消と保存の順序を再検査する。"""

    audio: bytes | None
    error: str | None
    duration_ms: int
    completed: float


class Worker:
    """供給元の同時実行を一件に保ち、日本語小説の変換だけを次の合成と重ねる。"""

    def __init__(
        self, store: JobStore, provider: Provider, encoder: AudioEncoder, batch_seconds: int,
        *, remote_queue: bool = False,
        claim_during_encoding: Callable[[str], ClaimedJob | None] | None = None,
        playback: PlaybackGroups | None = None,
        allowed_voices: dict[str, set[str]] | None = None,
    ):
        """外部キューがある場合のみ、小説再生に受付から応答までの待機枠を設ける。"""
        self.store = store
        self.provider = provider
        self._allowed = None if allowed_voices is None else {
            name: frozenset(items) for name, items in allowed_voices.items()
        }
        self._encoder = encoder
        self._batch_seconds = batch_seconds
        self._remote_queue = remote_queue
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._active_lock = threading.Lock()
        self._delivery_waiters: dict[str, threading.Event] = {}
        self._active: dict[str, threading.Event] = {}
        self._cancel_group = threading.Event()
        self.playback = playback if remote_queue and claim_during_encoding else None
        self._claim_during_encoding = claim_during_encoding if remote_queue else None
        self._encoding: dict[str, WorkWindow] = {}
        self._encoding_thread: threading.Thread | None = None
        self.thread = threading.Thread(target=self._loop, name="tts-worker")

    # 再起動前の待機分にも現在の登録範囲を適用する。一括分は同一主体・同一音声の検証後に通る。
    def _synthesize(self, job: ClaimedJob, window: WorkWindow, metrics: ProviderMetrics) -> bytes:
        if self._allowed is not None:
            if job.consumer not in self._allowed:
                raise ProviderError("consumer_disabled")
            if job.voice not in self._allowed[job.consumer]:
                raise ProviderError("voice_disabled")
        return self.provider.synthesize(job, window, metrics)

    def notify(self) -> None:
        """新しい受付または停止に備えて待機中のワーカーを起こす。"""
        self._wake.set()

    @contextmanager
    def watch_delivery(self, job_id: str) -> Iterator[threading.Event | None]:
        """初回状態読取前に一件だけ登録する。上限・重複時は従来の即時照会へ戻す。"""
        event = None
        with self._active_lock:
            if job_id not in self._delivery_waiters and len(self._delivery_waiters) < 8:
                event = threading.Event()
                self._delivery_waiters[job_id] = event

        # DB 操作と待機はロック外で行い、読取失敗時にも登録を解放する。
        try:
            yield event
        finally:
            if event is not None:
                with self._active_lock:
                    self._delivery_waiters.pop(job_id, None)

    def signal_delivery(self, job_id: str) -> None:
        """音声は保持せず、該当する要求に永続状態の再確認だけを通知する。"""
        with self._active_lock:
            event = self._delivery_waiters.get(job_id)
            if event is not None:
                event.set()

    def provider_ready(self, job_id: str) -> bool:
        """有効な PCM を変換中の一件に限り、供給元の処理済みを通知する。"""
        with self._active_lock:
            window = self._encoding.get(job_id)
            return bool(window and not window.cancelled.is_set() and not self._stop.is_set()
                        and window.deadline > time.monotonic())

    def cancel_active(self, job_id: str) -> None:
        """一文の中止は他の文に波及させず、全件停止時だけ供給元を取り消す。"""
        with self._active_lock:
            if job_id in self._active:
                self._active[job_id].set()
                if all(event.is_set() for event in self._active.values()):
                    self._cancel_group.set()
            if job_id in self._encoding:
                self._encoding[job_id].cancelled.set()
            event = self._delivery_waiters.get(job_id)
            if event is not None:
                event.set()

    def stop(self) -> None:
        """新しい派送を止め、合成と変換の双方に中断を通知する。待機は呼び出し元で行う。"""
        self._stop.set()
        with self._active_lock:
            self._cancel_group.set()
            for event in self._delivery_waiters.values():
                event.set()
            for signal in self._active.values():
                signal.set()
            for window in self._encoding.values():
                window.cancelled.set()

        # 待機中のワーカーも起こし、次の待機周期を待たず終了判定に進ませる。
        self.notify()

    def close(self) -> None:
        """実行中の合成と変換を回収し、所有する供給元を停止する。"""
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
        finally:
            self.stop()
            self._join_encoder()

    # 実行中の変換 ID をキューの実行状態と照合し、合成の同時実行は一回に保つ。
    def _claim(self) -> tuple[ClaimedJob, ...]:
        if any(window.cancelled.is_set() or window.deadline <= time.monotonic()
               for window in self._encoding.values()):
            return ()
        if self.playback:
            return self.playback.claim(tuple(self._encoding))

        # 一括非対応の構成では従来の一件用取得を使う。
        if self._encoding:
            claim = self._claim_during_encoding
            job = claim(next(iter(self._encoding))) if claim else None
        else:
            job = self.store.claim()
        return (job,) if job else ()

    # 取得と中断信号の登録を一つの排他区間にし、取消 API と同期する。
    def _dispatch(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            with self._active_lock:
                if self._stop.is_set():
                    break
                jobs = self._claim()
                if jobs:
                    self._active = {job.job_id: threading.Event() for job in jobs}
                    self._cancel_group = threading.Event()

            # 複数文の供給元を一度だけ呼び出す。単独なら従来の処理をそのまま使う。
            if not jobs:
                self._wake.wait(0.2)
                continue
            try:
                if len(jobs) == 1:
                    self._run(jobs[0], self._active[jobs[0].job_id])
                else:
                    self._run_group(jobs)
            finally:
                with self._active_lock:
                    self._active = {}
                    encoding = bool(self._encoding)

            # 前段の処理中に既に届いている後続もあるので、通知なしの無期限待機を避ける。
            if encoding:
                self._wake.wait(0.2)

    # 一つの日本語原文を供給元へ送り、実音声から得た境界で文ごとの PCM に分離する。
    # 境界が不確実でも、別の有料合成を自動で開始しない。
    def _joined_audio(
        self, jobs: tuple[ClaimedJob, ...], window: WorkWindow, metrics: PlaybackMetrics,
    ) -> dict[str, bytes]:
        texts = [job.text for job in jobs]
        joined = "\n".join(texts)
        if (not 2 <= len(jobs) <= MAX_PLAYBACK_ITEMS or len(joined) > MAX_PLAYBACK_TEXT
                or len({(job.voice, job.speed_milli) for job in jobs}) != 1
                or any(job.language != "ja" or job.consumer != "novel" or job.priority not in (0, 1)
                       for job in jobs)):
            raise ProviderError("invalid_playback_group")

        # 既存の Runpod 制限・期限・取消経路を共有し、結果の WAV を公開前に検査する。
        job = replace(jobs[0], text=joined, deadline_ms=min(item.deadline_ms for item in jobs))
        raw = self._synthesize(job, window, metrics)
        window.remaining()
        # PCM の検証・分割時間は adapter_ms の内数。
        split_started = time.monotonic()
        try:
            validate_pcm(raw)
            pieces = split_sentences(raw, texts)
        finally:
            metrics.split_ms = elapsed_ms(split_started)
        if len(pieces) != len(jobs):
            raise ProviderError("invalid_sentence_alignment")
        return {item.job_id: part for item, part in zip(jobs, pieces)}

    # 複数文の内で最も近い期限を守る。ID 付き PCM を受け取った後の取消は文ごとに扱う。
    def _run_group(self, jobs: tuple[ClaimedJob, ...]) -> None:
        started = time.monotonic()
        deadline = min(job.deadline_ms for job in jobs)
        seconds = min((deadline - now_ms()) / 1000, PLAYBACK_REQUEST_SECONDS)
        available = seconds - PLAYBACK_ENCODE_SECONDS - PLAYBACK_DELIVERY_SECONDS
        budget = min(seconds, max(INTERACTIVE_SECONDS, available))

        # 受理後の受信・分割・変換に同じ期限を使う。残り 32 秒未満の依頼では、
        # 従来どおり配信用 2 秒の確保より受付・実行時間を優先し、依頼期限は越えない。
        window = WorkWindow(
            started + max(budget, seconds - PLAYBACK_DELIVERY_SECONDS),
            self._cancel_group,
            submission_deadline=started + budget,
        )
        metrics = PlaybackMetrics(playback_group_id=jobs[0].job_id, playback_group_size=len(jobs))
        adapter_ms = None

        # 一回の供給元料金を代表行にのみ記録し、後続の文は同じ観測時間と実行 ID を保持する。
        def observation(job: ClaimedJob) -> ProviderMetrics:
            """共有実行のコストを合算しても二重計上しないようにする。"""
            return metrics if job is jobs[0] else replace(metrics, provider_cost_usd_micros=0)

        try:
            window.remaining()
            try:
                audio = self._joined_audio(jobs, window, metrics)
                received = time.monotonic()
            finally:
                adapter_ms = elapsed_ms(started)
            window.remaining()
            for job in jobs:
                validate_pcm(audio[job.job_id])

            # 変換スロットを再利用する前に、直前の変換・保存が終了したことを確認する。
            self._join_encoder()
            window.remaining()
            items = [
                _Conversion(job, audio[job.job_id], WorkWindow(window.deadline, self._active[job.job_id]),
                            observation(job), adapter_ms, received)
                for job in jobs
            ]
            self._start_encoder(items)
        except Exception as failure:
            for job in jobs:
                self.store.finish(job.job_id, None, self._error(job, failure),
                                  observation(job), adapter_ms, None)
                self.signal_delivery(job.job_id)

    # 取得済み一区間とその中断信号を受け、合成・形式変換を完了させる。
    # 音声または失敗と、その時点までの計測を保存する。ストア自体への書き込み失敗は上位に伝える。
    def _run(self, job: ClaimedJob, cancelled: threading.Event) -> None:
        # 永続化した要求期限を越えない範囲で優先度別の実行時間を設定し、以降は単調時計で測る。
        started_at = time.monotonic()
        seconds = (job.deadline_ms - now_ms()) / 1000
        request_deadline = started_at + seconds
        playback = job.consumer == "novel" and job.priority in (0, 1)
        submission_deadline = None
        if job.priority == 2:
            seconds = min(seconds, self._batch_seconds)
        elif playback and self._remote_queue:
            # 待機を含めた残り時間から変換と配信の余裕を引く。短い依頼では従来の実行枠を
            # 削らず、要求全体の期限を優先する。GPU の実行上限は供給元のポリシーで別に守る。
            available = min(seconds, PLAYBACK_REQUEST_SECONDS)
            queue_window = available - PLAYBACK_ENCODE_SECONDS - PLAYBACK_DELIVERY_SECONDS
            seconds = min(available, max(INTERACTIVE_SECONDS, queue_window))
            submission_deadline = started_at + seconds
            # 一括と同様、受理済みの同じ操作から音声を受け取る間だけ変換枠の残りを使う。
            seconds = max(seconds, available - PLAYBACK_DELIVERY_SECONDS)
        else:
            seconds = min(seconds, INTERACTIVE_SECONDS)
        window = WorkWindow(started_at + seconds, cancelled, submission_deadline=submission_deadline)
        metrics = ProviderMetrics()
        adapter_ms = None

        # 供給元とエンコードの時間を分離し、途中で失敗しても経過時間を記録できるようにする。
        try:
            window.remaining()
            started = time.monotonic()
            try:
                raw = self._synthesize(job, window, metrics)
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

            # 供給元を解放した後だけ変換を分離する。前の変換が長引いても PCM を積み増さない。
            if playback and job.language == "ja" and self._claim_during_encoding:
                # 壊れた応答で先読みを許可しない。変換側にも単独で呼ばれる経路の検査を残す。
                validate_pcm(raw)
                self._join_encoder()
                window.remaining()
                self._start_encoder([_Conversion(job, raw, window, metrics, adapter_ms)])
                return
        except Exception as failure:
            error = self._error(job, failure)
            self.store.finish(job.job_id, None, error, metrics, adapter_ms, None)
            return

        self._encode(job, raw, window, metrics, adapter_ms)

    # 供給元と変換の両方でワーカー停止、取消、区間上限と要求全体の期限を区別する。
    def _error(self, job: ClaimedJob, failure: Exception) -> str:
        if not isinstance(failure, ProviderError):
            logging.error("Unexpected synthesis failure for job %s", job.job_id)
            return "worker_error"
        error = str(failure)
        if error == "cancelled" and self._stop.is_set():
            return "worker_interrupted"
        if error == "deadline_exceeded" and now_ms() < job.deadline_ms:
            return "segment_timeout"
        return error

    # 変換失敗を含む最終状態を一度だけ保存する。保存障害は合成失敗として再試行しない。
    def _encode(
        self, job: ClaimedJob, raw: bytes, window: WorkWindow, metrics: ProviderMetrics, adapter_ms: int,
    ) -> None:
        item = _Conversion(job, raw, window, metrics, adapter_ms)
        self._persist(item, self._transcode(item))

    # 変換枠に MySQL の待ちを含めない。失敗した文だけを後続派送の対象から外す。
    def _transcode(self, item: _Conversion) -> _Encoded:
        job, window = item.job, item.window
        if isinstance(item.metrics, PlaybackMetrics) and item.received is not None:
            item.metrics.encode_wait_ms = elapsed_ms(item.received)
        audio = error = None
        started = time.monotonic()
        try:
            window.remaining()
            result = self._encoder.encode(item.raw, FORMATS[job.consumer], job.speed_milli, window)
            window.remaining()
            audio = result
        except Exception as failure:
            error = self._error(job, failure)

            # 失敗状態を永続化する前に、後続の派送を許す通知を取り下げる。
            with self._active_lock:
                self._encoding.pop(job.job_id, None)
        return _Encoded(audio, error, elapsed_ms(started), time.monotonic())

    # 変換済みでも保存待ちの間に取り消された音声や期限切れの音声は渡さない。
    def _persist(self, item: _Conversion, result: _Encoded) -> None:
        audio, error = result.audio, result.error
        if isinstance(item.metrics, PlaybackMetrics):
            item.metrics.store_wait_ms = elapsed_ms(result.completed)
            if error is None:
                try:
                    item.window.remaining()
                except ProviderError as failure:
                    audio, error = None, self._error(item.job, failure)
        self.store.finish(item.job.job_id, audio, error, item.metrics, item.adapter_ms, result.duration_ms)

    # 親スレッドだけが変換スロットを再利用する。回収中に取消ロックを保持しない。
    def _join_encoder(self) -> None:
        if self._encoding_thread is not None:
            self._encoding_thread.join()
            self._encoding_thread = None

    # 各文の PCM を独立して変換・確定し、完了した文から照会できるようにする。
    def _convert(self, item: _Conversion, result: _Encoded | None = None) -> None:
        try:
            self._persist(item, result if result is not None else self._transcode(item))
        except Exception:
            # 永続化できない場合は未確定の音声を再送せず、次の派送を止める。
            logging.error("TTS worker stopped because encoding persistence failed")
            self.stop()
        finally:
            with self._active_lock:
                self._encoding.pop(item.job.job_id, None)
            self.signal_delivery(item.job.job_id)
            self.notify()

    # 起動前に全件の取消対象を登録し、一組の変換と次の GPU 一回だけを重ねる。
    def _start_encoder(self, items: list[_Conversion]) -> None:
        def convert() -> None:
            """GPU へのアクセスは行わず、複数文だけ最大二件の CPU 変換を許す。"""
            try:
                if len(items) == 1:
                    self._convert(items[0])
                else:
                    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts-opus") as pool:
                        # 最大八文だけを保持する。一文の保存待ちでも二枠は後続の変換を進める。
                        pending = {pool.submit(self._transcode, item): item for item in items}
                        for future in as_completed(pending):
                            self._convert(pending[future], future.result())
            except Exception:
                logging.error("TTS encoding pool unavailable")
                self.stop()

        thread = threading.Thread(target=convert, name="tts-novel-encode")
        with self._active_lock:
            if len(items) == 1:
                items[0].window.remaining()
            self._encoding = {item.job.job_id: item.window for item in items}
            try:
                thread.start()
                self._encoding_thread = thread
                # 変換中の先頭は保存を待つ間にも後続の受付を解放できる。
                for item in items:
                    event = self._delivery_waiters.get(item.job.job_id)
                    if event is not None:
                        event.set()
            except Exception:
                self._encoding = {}
                raise
