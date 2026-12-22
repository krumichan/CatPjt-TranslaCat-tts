"""Runpod の非同期アダプター。"""

import base64
import binascii
import json
import logging
import re
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .contract import MAX_AUDIO_BYTES, ClaimedJob, ProviderError, ProviderMetrics, WorkWindow, now_ms


RUNPOD_STATUS_ATTEMPTS = 3
RUNPOD_STATUS_TIMEOUT_SECONDS = 4.0
PLAYBACK_EXECUTION_MS = 30_000
PLAYBACK_CANCELLATION_GRACE_MS = 10_000


class _RequestFailure(ProviderError):
    """公開エラーコードは維持し、内部には固定の分類と一時障害の区別だけを持つ。"""

    def __init__(self, cause: str, *, transient: bool = False):
        super().__init__("runpod_unavailable")
        self.cause = cause
        self.transient = transient


@dataclass
class _RunpodTrace:
    """合成ごとに直前の既知の状態を持つ。識別子・本文・例外の詳細は記録しない。"""

    operation: str = "run"
    phase: str = "submission"
    attempt: int = 1

    def failure(self, error: ProviderError, *, retryable: bool = False) -> None:
        """分類済みの原因と同一照会内の試行番号を記録し、通常の中断は除外する。"""
        if isinstance(error, _RequestFailure):
            cause = error.cause
        else:
            # 未知の例外文字列をログに展開しない。応答が期限後に届いた場合も区別する。
            code = str(error)
            if code == "cancelled":
                return
            cause = code if code in (
                "deadline_exceeded", "invalid_runpod_id", "invalid_runpod_response",
                "invalid_runpod_audio", "runpod_job_failed",
            ) else "provider_error"

        logging.getLogger(__name__).warning(
            "tts_runpod_failure operation=%s phase=%s cause=%s attempt=%d outcome=%s",
            self.operation, self.phase, cause, self.attempt, "retryable" if retryable else "stop",
        )


class NoRedirect(HTTPRedirectHandler):
    """認証ヘッダーを別ホストへ転送させない。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _RunpodHttp:
    """接続を再利用する範囲を、一つの再生区間の受付と照会に限定する。"""

    def __init__(self, endpoint):
        self._endpoint = endpoint
        self._opener = build_opener(ProxyHandler({}), NoRedirect())
        self._current = ContextVar("runpod_connection", default=None)

    @contextmanager
    def playback(self):
        """検査済みの接続先だけを使い、並行する合成ごとに接続を分離する。"""
        # 本番は標準の証明書・ホスト名検証を有効にし、平文通信は隔離試験に限る。
        client = HTTPSConnection if self._endpoint.scheme == "https" else HTTPConnection
        connection = client(self._endpoint.hostname, self._endpoint.port)
        token = self._current.set(connection)
        try:
            yield
        finally:
            self._current.reset(token)
            connection.close()

    @contextmanager
    def open(self, request: Request, timeout: float):
        """一回だけ送信する。既存接続の切断時も再試行の可否は呼出元が決める。"""
        connection = self._current.get()
        # LL とバッチは従来どおり個別に接続する。
        if connection is None:
            with self._opener.open(request, timeout=timeout) as response:
                yield response
            return

        # 再送できない POST（受付・取消）は常に新規接続で送る。
        try:
            if request.get_method() == "POST":
                connection.close()
            connection.timeout = timeout
            if connection.sock is not None:
                connection.sock.settimeout(timeout)

            connection.request(
                request.get_method(), request.selector, request.data, dict(request.header_items()),
            )
            with connection.getresponse() as response:
                if not 200 <= response.status < 300:
                    raise HTTPError("", response.status, "", {}, None)
                yield response
        except (HTTPException, OSError):
            connection.close()
            raise

    def read(self, response, limit: int, deadline: float) -> bytes:
        """上限を越えて読み込まず、応答が途中で途切れた接続は再利用しない。"""
        connection = self._current.get()
        if connection is None:
            return response.read(limit)

        # 少量ずつ届く応答でも、一つの照会の時限を受信ごとに延長しない。
        data = bytearray()
        while len(data) < limit:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError()
            if connection.sock is not None:
                connection.sock.settimeout(remaining)
            chunk = response.read1(min(65536, limit - len(data)))
            if not chunk:
                if getattr(response, "length", None):
                    raise HTTPException("incomplete_response")
                break
            data.extend(chunk)
        return bytes(data)


class RunpodProvider:
    """Runpod の /run、/status、/cancel で一件ずつ合成する。"""

    def __init__(self, base: str, token: str, poll_seconds: float = 0.25):
        """本番 API ホストまたは検証用の loopback エンドポイントを選定する。"""
        # 資格情報を保持する前に、受け付ける本番 URL と隔離テストの接続先を検査する。
        parsed = urlsplit(base)
        remote = re.fullmatch(r"https://api\.runpod\.ai/v2/[A-Za-z0-9_-]+", base)
        local = (
            parsed.scheme == "http"
            and parsed.hostname == "127.0.0.1"
            and parsed.port is not None
            and not parsed.username
            and not parsed.password
            and not parsed.query
            and not parsed.fragment
        )
        if not (remote or local) or not token:
            raise ValueError("invalid_runpod_config")

        # 検査済みホスト用に構成し、クライアントが環境プロキシやリダイレクトで資格情報を転送しないようにする。
        self._base = base.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self._http = _RunpodHttp(parsed)
        self._poll_seconds = poll_seconds

    # レスポンス全体を制限し、供給元の本文や URL をクライアントに返さない。
    def _request(self, path: str, method: str, timeout: float, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(self._base + path, method=method, data=data, headers=self._headers)
        # Base64 の最大長に応答メタデータの分を加える。JSON に渡す前に一バイト余分に読み、上限超過を識別する。
        max_response = ((MAX_AUDIO_BYTES + 2) // 3) * 4 + 65_536
        receiving = False
        try:
            deadline = time.monotonic() + timeout
            with self._http.open(request, timeout=timeout) as response:
                receiving = True
                body = self._http.read(response, max_response + 1, deadline)
            if len(body) <= max_response:
                result = json.loads(body)
                if isinstance(result, dict):
                    return result
        except HTTPError as error:
            # 一時的な HTTP 障害だけを照会の再試行対象にする。認可拒否はその場で返す。
            status = error.code
            error.close()
            transient = status in (408, 429) or 500 <= status < 600
            cause = f"http_{status}" if 100 <= status < 600 else "http_error"
            raise _RequestFailure(cause, transient=transient) from None
        except (OSError, HTTPException) as error:
            # LL とバッチの urllib は接続タイムアウトを URLError に包む場合がある。
            underlying = error.reason if isinstance(error, URLError) else error
            if isinstance(underlying, TimeoutError):
                cause = "receive_timeout" if receiving else "request_timeout"
            else:
                cause = "receive_transport" if receiving else "request_transport"
            raise _RequestFailure(cause, transient=True) from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            # 切れた JSON は同じ ID の照会に限り回復できる。POST は呼出側でも再送しない。
            raise _RequestFailure("malformed_json", transient=True) from None
        except (ValueError, RecursionError):
            raise _RequestFailure("invalid_response") from None
        raise ProviderError("invalid_runpod_response")

    def synthesize(self, job: ClaimedJob, window: WorkWindow, metrics: ProviderMetrics) -> bytes:
        """非同期実行を一度だけ依頼し、終端または停止まで状態を追跡する。"""
        playback = job.consumer == "novel" and job.priority in (0, 1)
        trace = _RunpodTrace()
        try:
            with self._http.playback() if playback else nullcontext():
                return self._synthesize(job, window, metrics, trace)
        except ProviderError as error:
            trace.failure(error)
            raise

    # 再生用接続の寿命より内側で、受付結果の検査と必要な取消までを完了する。
    def _synthesize(
        self, job: ClaimedJob, window: WorkWindow, metrics: ProviderMetrics, trace: _RunpodTrace,
    ) -> bytes:
        # モデルに渡す絶対期限と供給元ジョブの保持期限を区別する。
        submission = window
        if window.submission_deadline is not None:
            submission = WorkWindow(window.submission_deadline, window.cancelled)
        budget_ms = int(submission.remaining() * 1000)
        # 待機と通信の余裕を GPU 実行枠へ加算しない。LL とバッチは従来の期限を使う。
        execution_ms = budget_ms
        ttl_ms = max(10_000, budget_ms)
        if job.consumer == "novel" and job.priority in (0, 1):
            execution_ms = min(budget_ms, PLAYBACK_EXECUTION_MS)
            # 受信猶予中や時限直後の取消まで同じ ID を保持する。モデルの実行期限は延長しない。
            receipt_ms = int(window.remaining() * 1000)
            ttl_ms = max(ttl_ms, receipt_ms + PLAYBACK_CANCELLATION_GRACE_MS)

        payload = {
            "input": {
                "job_id": job.job_id, "text": job.text, "language": job.language,
                "voice": job.voice, "deadline_ms": now_ms() + budget_ms,
            },
            "policy": {"executionTimeout": max(5000, execution_ms), "ttl": ttl_ms},
        }
        response = self._request("/run", "POST", min(2.0, submission.remaining()), payload)
        # 受理された ID を検証してから照会・取消パスを作る。ID が得られない場合も同じ生成要求を送信し直さない。
        remote_id = response.get("id")
        if not isinstance(remote_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", remote_id):
            raise ProviderError("invalid_runpod_id")
        route_id = quote(remote_id, safe="")

        # 既知の終端に達する前に通信または時限で停止した場合は既知 ID を取り消す。
        terminal = False
        try:
            # 受付自体の遅延は救済しない。検証済み ID の照会からのみ受信の残り時間を使う。
            if submission is not window:
                submission.remaining()
            while response.get("status") in ("IN_QUEUE", "IN_PROGRESS"):
                self._record(response, metrics)
                # 待機中の失効はまだ照会していないため試行番号をゼロに戻す。
                trace.operation = "status"
                trace.phase = "queue" if response.get("status") == "IN_QUEUE" else "execution"
                trace.attempt = 0
                window.cancelled.wait(min(self._poll_seconds, window.remaining()))
                response = self._poll_status(route_id, window, trace)
            terminal = response.get("status") in ("COMPLETED", "FAILED", "TIMED_OUT", "CANCELLED")
            trace.phase = response["status"].lower() if terminal else "unknown_status"
            self._record(response, metrics)
            # 上流が完了していてもローカルの取消・時限を優先し、失効後の音声を保存へ渡さない。
            window.remaining()
            if response.get("status") != "COMPLETED":
                raise ProviderError("runpod_job_failed")

            # Runpod 標準の状態情報と独立した TTS handler の PCM WAV 契約を検証する。
            output = response.get("output")
            encoded = output.get("wav_base64") if isinstance(output, dict) else None
            if isinstance(encoded, str):
                try:
                    audio = base64.b64decode(encoded, validate=True)
                    if 0 < len(audio) <= MAX_AUDIO_BYTES:
                        return audio
                except (ValueError, binascii.Error):
                    pass
            raise ProviderError("invalid_runpod_audio")
        # 終端未確認時だけ供給元の実行を止める。取消の通信失敗で元のエラーを置き換えない。
        finally:
            if not terminal:
                try:
                    self._record(self._request(f"/cancel/{route_id}", "POST", 1.0, {}), metrics)
                except ProviderError as error:
                    _RunpodTrace("cancel", "cleanup").failure(error)

    # 受付済みの ID を照会する。再試行の待機も元の期限を共有し、取消を優先する。
    def _poll_status(self, route_id: str, window: WorkWindow, trace: _RunpodTrace) -> dict:
        for attempt in range(1, RUNPOD_STATUS_ATTEMPTS + 1):
            timeout = min(RUNPOD_STATUS_TIMEOUT_SECONDS, window.remaining())
            trace.attempt = attempt
            try:
                return self._request(f"/status/{route_id}", "GET", timeout)
            except _RequestFailure as error:
                if not error.transient or attempt == RUNPOD_STATUS_ATTEMPTS:
                    # 照会中に呼出側の期限が切れた場合も、実際の HTTP エラーは診断用に残す。
                    try:
                        window.remaining()
                    except ProviderError:
                        trace.failure(error)
                        raise
                    raise
                # 待機中も期限が進むため、再送済みではなく再試行可能な失敗として記録する。
                trace.failure(error, retryable=True)
                window.cancelled.wait(min(self._poll_seconds, window.remaining()))

    # Worker の追加報告と Runpod の待ち時間を区別し、不明値を埋めない。
    @staticmethod
    def _record(response: dict, metrics: ProviderMetrics) -> None:
        output = response.get("output")
        output = output if isinstance(output, dict) else {}
        values = {
            "provider_queue_ms": response.get("delayTime"),
            "provider_execution_ms": response.get("executionTime"),
            "cold_start_ms": output.get("cold_start_ms"),
            "engine_ms": output.get("engine_ms"),
            "provider_cost_usd_micros": output.get("provider_cost_usd_micros"),
        }

        # 真偽値や文字列は計測値に変換しない。JSON の整数精度で扱える範囲だけ反映する。
        for field, value in values.items():
            if type(value) is int and 0 <= value <= 2**53 - 1:
                setattr(metrics, field, value)

    def close(self) -> None:
        """永続的なローカル資源は使用しない。"""
