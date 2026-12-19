"""Runpod の非同期アダプター。"""

import base64
import binascii
import json
import re
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .contract import MAX_AUDIO_BYTES, ClaimedJob, ProviderError, ProviderMetrics, WorkWindow, now_ms


RUNPOD_STATUS_ATTEMPTS = 3
RUNPOD_STATUS_TIMEOUT_SECONDS = 4.0
PLAYBACK_EXECUTION_MS = 30_000


class _RetryableStatusError(ProviderError):
    """同じ実行 ID の照会を再試行できる一時エラー。"""


class NoRedirect(HTTPRedirectHandler):
    """認証ヘッダーを別ホストへ転送させない。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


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
        self._http = build_opener(ProxyHandler({}), NoRedirect())
        self._poll_seconds = poll_seconds

    # レスポンス全体を制限し、供給元の本文や URL をクライアントに返さない。
    def _request(self, path: str, method: str, timeout: float, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(self._base + path, method=method, data=data, headers=self._headers)
        # Base64 の最大長に応答メタデータの分を加える。JSON に渡す前に一バイト余分に読み、上限超過を識別する。
        max_response = ((MAX_AUDIO_BYTES + 2) // 3) * 4 + 65_536
        try:
            with self._http.open(request, timeout=timeout) as response:
                body = response.read(max_response + 1)
            if len(body) <= max_response:
                result = json.loads(body)
                if isinstance(result, dict):
                    return result
        except HTTPError as error:
            # 一時的な HTTP 障害だけを照会の再試行対象にする。認可拒否はその場で返す。
            status = error.code
            error.close()
            if method == "GET" and (status in (408, 429) or 500 <= status < 600):
                raise _RetryableStatusError("runpod_unavailable") from None
            raise ProviderError("runpod_unavailable") from None
        except (OSError, HTTPException):
            # 応答が途切れても生成依頼と取消は再送しない。
            if method == "GET":
                raise _RetryableStatusError("runpod_unavailable") from None
            raise ProviderError("runpod_unavailable") from None
        except (ValueError, RecursionError):
            raise ProviderError("runpod_unavailable") from None
        raise ProviderError("invalid_runpod_response")

    def synthesize(self, job: ClaimedJob, window: WorkWindow, metrics: ProviderMetrics) -> bytes:
        """非同期実行を一度だけ依頼し、終端または停止まで状態を追跡する。"""
        # local job ID と短い供給元 TTL で、応答紛失時の無制限な実行を防ぐ。
        budget_ms = int(window.remaining() * 1000)
        # 待機と通信の余裕を GPU 実行枠へ加算しない。LL とバッチは従来の期限を使う。
        execution_ms = budget_ms
        if job.consumer == "novel" and job.priority in (0, 1):
            execution_ms = min(budget_ms, PLAYBACK_EXECUTION_MS)

        payload = {
            "input": {
                "job_id": job.job_id, "text": job.text, "language": job.language,
                "voice": job.voice, "deadline_ms": now_ms() + budget_ms,
            },
            "policy": {"executionTimeout": max(5000, execution_ms), "ttl": max(10_000, budget_ms)},
        }
        response = self._request("/run", "POST", min(2.0, window.remaining()), payload)
        # 受理された ID を検証してから照会・取消パスを作る。ID が得られない場合も同じ生成要求を送信し直さない。
        remote_id = response.get("id")
        if not isinstance(remote_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", remote_id):
            raise ProviderError("invalid_runpod_id")
        route_id = quote(remote_id, safe="")

        # 既知の終端に達する前に通信または時限で停止した場合は既知 ID を取り消す。
        terminal = False
        try:
            while response.get("status") in ("IN_QUEUE", "IN_PROGRESS"):
                self._record(response, metrics)
                window.cancelled.wait(min(self._poll_seconds, window.remaining()))
                response = self._poll_status(route_id, window)
            terminal = response.get("status") in ("COMPLETED", "FAILED", "TIMED_OUT", "CANCELLED")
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
                except ProviderError:
                    pass

    # 受付済みの ID を照会する。再試行の待機も元の期限を共有し、取消を優先する。
    def _poll_status(self, route_id: str, window: WorkWindow) -> dict:
        for attempt in range(1, RUNPOD_STATUS_ATTEMPTS + 1):
            try:
                timeout = min(RUNPOD_STATUS_TIMEOUT_SECONDS, window.remaining())
                return self._request(f"/status/{route_id}", "GET", timeout)
            except _RetryableStatusError:
                if attempt == RUNPOD_STATUS_ATTEMPTS:
                    raise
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
            "provider_cost_usd_micros": output.get("provider_cost_usd_micros"),
        }

        # 真偽値や文字列は計測値に変換しない。JSON の整数精度で扱える範囲だけ反映する。
        for field, value in values.items():
            if type(value) is int and 0 <= value <= 2**53 - 1:
                setattr(metrics, field, value)

    def close(self) -> None:
        """永続的なローカル資源は使用しない。"""
