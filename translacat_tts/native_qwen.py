"""既存の Qwen3-TTS 0.6B Q4_0 CUDA サーバーを専用子プロセスとして操作する。"""

import http.client
import json
import os
import queue
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

from .contract import MAX_AUDIO_BYTES, ClaimedJob, ProviderError, ProviderMetrics, WorkWindow, elapsed_ms


LANGUAGES = {"ja": "Japanese", "en": "English", "ko": "Korean"}


class QwenProvider:
    """一件ずつ合成し、終了・失敗・取消時に所有する CUDA 子プロセスを回収する。"""

    def __init__(self, executable: Path, model: Path):
        """検証済みのローカル CUDA 実行ファイルと 0.6B モデルを選択する。"""
        # 実体のパスとモデルサイズを検証する。不正な構成では子プロセスを起動する前に失敗する。
        self._executable = executable.resolve(strict=True)
        self._model = model.resolve(strict=True)
        config = json.loads((self._model / "config.json").read_text(encoding="utf-8"))
        if config.get("tts_model_size") != "0b6":
            raise ValueError("expected_qwen_0b6")

        # 設定だけを保持し、実際の合成が要求されるまでプロセスもログ読み取りも始めない。
        self._child: subprocess.Popen | None = None
        self._port = 0
        self._reader: threading.Thread | None = None
        self.evidence: dict = {}

    # ネイティブログの合成内容は保存せず、ビルドと CUDA Q4_0 の固定証拠だけを残す。
    @staticmethod
    def _read_engine_log(child: subprocess.Popen, evidence: dict) -> None:
        for line in child.stdout:
            text = line.strip()
            if text.startswith("build:"):
                evidence["engine_build"] = text.split(":", 1)[1].strip()
            if text.startswith("CUDA talker: resident fused step ready") and "q4_0 weights" in text:
                evidence["cuda_talker_q4_0"] = True
            if text.startswith("CUDA CP: resident fused step ready") and "q4_0" in text:
                evidence["cuda_code_predictor_q4_0"] = True
            if text.startswith("GPU fused Talker+CP steps ENABLED"):
                evidence["cuda_fused_steps"] = True

    # 一時的な TCP ポートを選ぶ。ノード内のネイティブポートは実行環境で隔離する。
    @staticmethod
    def _local_port() -> int:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            return listener.getsockname()[1]

    # ループバックに直接接続し、任意ホストやリダイレクトに合成入力を送信しない。
    def _request(self, method: str, path: str, timeout: float, payload: dict | None = None) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self._port, timeout=timeout)
        try:
            # 日本語を UTF-8 で渡し、ネイティブ側の JSON エスケープ処理に依存しない。
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
            connection.request(method, path, data, {"Content-Type": "application/json"})
            reply = connection.getresponse()
            return reply.status, reply.read(MAX_AUDIO_BYTES + 1)
        finally:
            connection.close()

    # 子のピーク常駐メモリは Linux が記録する VmHWM から取得する。
    def _process_peak_rss(self) -> int | None:
        try:
            status = Path(f"/proc/{self._child.pid}/status").read_text(encoding="utf-8")
            field = re.search(r"^VmHWM:\s+(\d+) kB$", status, flags=re.MULTILINE)
            return int(field[1]) * 1024 if field else None
        except OSError:
            return None

    # 親トークンを継承せずに起動し、Q4_0 の CUDA 常駐パスと readiness の両方を確認する。
    def _ensure_ready(self, window: WorkWindow, metrics: ProviderMetrics) -> None:
        if self._child is not None and self._child.poll() is None:
            metrics.cold_start_ms = 0
            return
        self.close()
        started = time.monotonic()
        self.evidence = {"model_size": "0b6", "quantization": "Q4_0"}
        try:
            self._port = self._local_port()
            env = {key: value for key, value in os.environ.items() if not key.startswith("TTS_")}
            env.update(QWEN_CUDA_FUSED_TALKER="1", QWEN_CUDA_CONVDEC="1", QWEN_CANCEL_ON_DISCONNECT="1")
            command = [
                str(self._executable), "-d", str(self._model), "--backend", "cuda", "--int4",
                "--threads", "2", "--serve", str(self._port), "--max-request-seconds", "30",
            ]
            self._child = subprocess.Popen(command, cwd=self._executable.parent, env=env, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
            self._reader = threading.Thread(target=self._read_engine_log, args=(self._child, self.evidence))
            self._reader.start()

            # モデル読み込みと事前ウォームアップが終わるまで初回の作業予算を消費する。
            while self._child.poll() is None:
                try:
                    status, _ = self._request("GET", "/v1/health", min(0.2, window.remaining()))
                    if status == 200 and all(self.evidence.get(key) for key in (
                        "cuda_talker_q4_0", "cuda_code_predictor_q4_0", "cuda_fused_steps",
                    )):
                        self.evidence["loaded_process_peak_rss_bytes"] = self._process_peak_rss()
                        return
                except (OSError, http.client.HTTPException):
                    pass
                window.cancelled.wait(min(0.05, window.remaining()))
            raise ProviderError("qwen_engine_unavailable")
        finally:
            metrics.cold_start_ms = elapsed_ms(started)

    def synthesize(self, job: ClaimedJob, window: WorkWindow, metrics: ProviderMetrics) -> bytes:
        """WAV 合成を一度だけ依頼し、時限超過時は実行を停止して次の利用者へ移る。"""
        metrics.provider_cost_usd_micros = 0
        try:
            window.remaining()
            self._ensure_ready(window, metrics)

            # 単調時計と取消を HTTP 応答とは独立に監視する。POST は再試行しない。
            started = time.monotonic()
            timeout = window.remaining()
            result = queue.Queue(maxsize=1)
            payload = {"text": job.text, "language": LANGUAGES[job.language], "speaker": job.voice.lower(), "seed": 42}

            def request_audio():
                """専用スレッドで HTTP の終端を一度だけ通知する。"""
                try:
                    result.put(self._request("POST", "/v1/tts", timeout, payload))
                except (OSError, http.client.HTTPException):
                    result.put((503, b""))

            call = threading.Thread(target=request_audio)
            call.start()
            try:
                while True:
                    try:
                        status, audio = result.get(timeout=min(0.05, window.remaining()))
                        break
                    except queue.Empty:
                        continue
                window.remaining()
                if status != 200 or not 44 <= len(audio) <= MAX_AUDIO_BYTES:
                    raise ProviderError("qwen_generation_failed")
                self.evidence["last_process_peak_rss_bytes"] = self._process_peak_rss()
                return audio
            except ProviderError:
                self.close()
                raise
            finally:
                call.join()
                metrics.provider_execution_ms = elapsed_ms(started)
        except ProviderError:
            self.close()
            raise
        except OSError:
            self.close()
            raise ProviderError("qwen_engine_unavailable") from None

    def close(self) -> None:
        """現在所有している子とログ読み取りを回収する。"""
        child, self._child = self._child, None
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait()
            self._reader.join()
            child.stdout.close()
