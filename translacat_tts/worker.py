"""キューから区間を一件ずつ取得して合成、エンコード、確定を行う。"""

import io
import logging
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

from .contract import FORMATS, MAX_AUDIO_BYTES, ClaimedJob, ProviderError, ProviderMetrics, WorkWindow, elapsed_ms, now_ms
from .ports import JobStore, Provider, StoreUnavailable


class Encoder:
    """PCM WAV を LL の WAV または小説用 Ogg Opus に揃える。"""

    def __init__(self, ffmpeg: str, work_dir: Path, wav_rate: int):
        """ffmpeg の実行ファイル、一時保存領域、LL 出力レートを設定する。"""
        self._ffmpeg = ffmpeg
        self._work_dir = work_dir
        self._wav_rate = wav_rate

    def encode(self, audio: bytes, output_format: str, speed_milli: int, window: WorkWindow) -> bytes:
        """空や不正な WAV を拒否し、途切れのない結果を期限内に返す。"""
        # デコーダに渡す前に PCM フレーム長と最大生成時間を検証する。
        try:
            with wave.open(io.BytesIO(audio), "rb") as pcm:
                frames, rate = pcm.getnframes(), pcm.getframerate()
                if (
                    rate < 8_000
                    or rate > 96_000
                    or not 0 < frames <= rate * 35
                    or not 1 <= pcm.getnchannels() <= 2
                    or len(pcm.readframes(frames)) != frames * pcm.getnchannels() * pcm.getsampwidth()
                ):
                    raise ProviderError("invalid_provider_wav")

                # PCM 形式と速度が要求どおりなら、期限だけ確認して再エンコードを避ける。
                if (
                    output_format == "wav"
                    and speed_milli == 1000
                    and (rate, pcm.getnchannels(), pcm.getsampwidth()) == (self._wav_rate, 1, 2)
                ):
                    window.remaining()
                    return audio
        except (wave.Error, EOFError) as error:
            raise ProviderError("invalid_provider_wav") from error

        # 一時ファイルを所有するプロセスが停止してから、出力の公開または削除に進む。
        options = (["-c:a", "pcm_s16le", "-ar", str(self._wav_rate)] if output_format == "wav" else
                   ["-c:a", "libopus", "-b:a", "24k", "-vbr", "off", "-frame_duration", "20",
                    "-application", "voip", "-f", "ogg"])
        speed_filter = ["-af", f"atempo={speed_milli / 1000:.3f}"] if speed_milli != 1000 else []
        with tempfile.TemporaryDirectory(prefix="encode-", dir=self._work_dir) as directory:
            source = Path(directory) / "input.wav"
            target = Path(directory) / ("output.wav" if output_format == "wav" else "output.ogg")
            # 入出力はこの区間専用の一時領域に置く。ソースの書き込みが終わってからエンコーダーに渡す。
            source.write_bytes(audio)
            command = [self._ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-map_metadata", "-1",
                       "-ac", "1", *speed_filter, *options, str(target)]
            try:
                # 待機中も作業期限と取り消しを確認する。処理途中で抜けるときは子を停止してから領域を解放する。
                with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child:
                    try:
                        while child.poll() is None:
                            window.cancelled.wait(min(window.remaining(), 0.025))
                        window.remaining()
                        if child.returncode != 0:
                            raise ProviderError("encoding_failed")
                    finally:
                        if child.poll() is None:
                            child.kill()

                # 正常終了したプロセスの出力だけを読み、保存できる最大サイズを確認する。
                with target.open("rb") as output:
                    result = output.read(MAX_AUDIO_BYTES + 1)
                if 0 < len(result) <= MAX_AUDIO_BYTES:
                    return result
            except OSError:
                raise ProviderError("encoding_unavailable") from None
        raise ProviderError("encoding_failed")


class Worker:
    """非プリエンプティブな単一区間ワーカー。"""

    def __init__(self, store: JobStore, provider: Provider, encoder: Encoder, batch_seconds: int):
        """ワーカー、資源、実行中区間の停止シグナルを準備する。"""
        self.store = store
        self.provider = provider
        self._encoder = encoder
        self._batch_seconds = batch_seconds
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
        seconds = (job.deadline_ms - now_ms()) / 1000
        if job.priority == 2:
            seconds = min(seconds, self._batch_seconds)
        else:
            seconds = min(seconds, 30)
        window = WorkWindow(time.monotonic() + seconds, cancelled)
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

            started = time.monotonic()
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
