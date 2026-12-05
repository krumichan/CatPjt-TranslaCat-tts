"""LL と小説バックエンドが利用する FastAPI 内部アプリ。"""

import hmac
import json
import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect

from .contract import CONTENT_TYPES, JobRequest, RequestError, now_ms
from .native_qwen import QwenProvider
from .providers import RunpodProvider
from .store import Store, StoreUnavailable
from .worker import Encoder, Worker


JOBS = "/internal/v1/tts/jobs"
JOB_ID = re.compile(r"[a-f0-9]{32}")
KEY_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,128}")
MAX_BODY = 8192
ERROR_STATUS = {"idempotency_conflict": 409, "queue_full": 429}
RESPONSE_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


# トークンから利用者範囲を決め、本文や URL からの権限指定を受け付けない。
def _consumer(request: Request, tokens: dict[str, bytes]) -> str | None:
    headers = request.headers.getlist("Authorization")
    if len(headers) == 1 and headers[0].startswith("Bearer "):
        provided = headers[0][7:].encode("latin-1")
        for consumer, token in tokens.items():
            if hmac.compare_digest(provided, token):
                return consumer
    return None


# 入力の長さをフレーミングと実データで確認し、上限以上の本文を保持しない。
async def _read_body(request: Request) -> dict:
    mime = request.headers.get("content-type", "").partition(";")[0]
    if mime.strip().lower() != "application/json" or request.headers.get("transfer-encoding"):
        raise RequestError("expected_json")
    lengths = request.headers.getlist("content-length")
    if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0]):
        raise RequestError("invalid_content_length")
    length = int(lengths[0])
    if not 0 < length <= MAX_BODY:
        raise RequestError("invalid_content_length")

    # 途中切断と UTF-8/JSON の不正は、何も受け付けずに固定コードへ変換する。
    body = bytearray()
    try:
        async for chunk in request.stream():
            if len(body) + len(chunk) > length:
                raise RequestError("invalid_content_length")
            body.extend(chunk)
        if len(body) != length:
            raise RequestError("invalid_content_length")
        return json.loads(body.decode("utf-8"))
    except RequestError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError, ClientDisconnect):
        raise RequestError("invalid_json") from None


# 応答や音声を中間キャッシュに保持させず、ブラウザーの種別推測を抑止する。
def _json(data: dict, status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status, headers=RESPONSE_HEADERS)


def create_app(tokens: dict[str, str], voices: set[str], worker: Worker,
               erase_content: Callable[[str, str], bool] | None = None) -> FastAPI:
    """実行・保存を注入した内部 HTTP アプリを作成する。起動とワーカーの所有権は呼び出し元にある。"""
    app = FastAPI(title="TranslaCat TTS Internal", docs_url=None, redoc_url=None, openapi_url=None,
                  redirect_slashes=False)
    token_bytes = {consumer: token.encode("ascii") for consumer, token in tokens.items()}

    @app.exception_handler(StoreUnavailable)
    async def storage_unavailable(_request: Request, _error: StoreUnavailable) -> JSONResponse:
        """DB エラーの本文や接続情報を出さず、一時的な受付停止を通知する。"""
        return _json({"error": "store_unavailable"}, 503)

    @app.get("/healthz")
    def health() -> JSONResponse:
        """受付ワーカーの稼働状態を返す。供給元やモデルを呼ばない。"""
        state = worker.thread.is_alive()
        return _json({"status": "ok" if state else "worker_unavailable"}, 200 if state else 503)

    @app.post(JOBS)
    async def submit(request: Request) -> JSONResponse:
        """単一区間を冪等に受付し、同じキーは既存ジョブの状態を返す。"""
        accepted_ms = now_ms()
        consumer = _consumer(request, token_bytes)
        if consumer is None:
            return _json({"error": "unauthorized"}, 401)
        if not worker.thread.is_alive():
            return _json({"error": "worker_unavailable"}, 503)

        # 受付は短い DB トランザクションだけを待ち、供給元の実行は別ワーカーに渡す。
        try:
            keys = request.headers.getlist("Idempotency-Key")
            if len(keys) != 1 or not KEY_PATTERN.fullmatch(keys[0]):
                raise RequestError("invalid_idempotency_key")
            command = JobRequest.parse(await _read_body(request), consumer, accepted_ms, voices)
            job_id, duplicate = await run_in_threadpool(worker.store.submit, consumer, keys[0], command, accepted_ms)
        except RequestError as failure:
            error = str(failure)
            return _json({"error": error}, ERROR_STATUS.get(error, 400))
        worker.notify()
        state = await run_in_threadpool(worker.store.status, consumer, job_id)
        return _json(state, 200 if duplicate else 202)

    # 検索と停止に同じ所有者条件を使い、別利用者のジョブを公開しない。
    def job_response(request: Request, job_id: str, *, audio: bool = False, cancel: bool = False,
                     erase: bool = False) -> Response:
        consumer = _consumer(request, token_bytes)
        if consumer is None:
            return _json({"error": "unauthorized"}, 401)
        if not JOB_ID.fullmatch(job_id):
            return _json({"error": "not_found"}, 404)
        store = worker.store
        if erase and erase_content is not None:
            if not erase_content(consumer, job_id):
                return _json({"error": "not_found"}, 404)
            worker.cancel_active(job_id)
        if cancel and store.cancel(consumer, job_id):
            worker.cancel_active(job_id)

        state = store.status(consumer, job_id)
        if state is None:
            return _json({"error": "not_found"}, 404)
        if not audio:
            return _json(state)
        data = store.audio(consumer, job_id) if state["state"] == "succeeded" else None
        if data is None:
            return _json({"error": "audio_unavailable", "state": state["state"]}, 409)
        return Response(data, media_type=CONTENT_TYPES[state["format"]], headers=RESPONSE_HEADERS)

    @app.get(JOBS + "/{job_id}")
    def lookup(request: Request, job_id: str) -> Response:
        """本人のジョブと試行ごとの計測値を取得する。"""
        return job_response(request, job_id)

    @app.get(JOBS + "/{job_id}/audio")
    def download(request: Request, job_id: str) -> Response:
        """本人の確定オーディオをバイナリで取得する。"""
        return job_response(request, job_id, audio=True)

    @app.delete(JOBS + "/{job_id}")
    def cancel(request: Request, job_id: str) -> Response:
        """待機ジョブを取り消し、実行中の場合は停止要求を記録する。"""
        return job_response(request, job_id, cancel=True)

    if erase_content is not None:
        @app.delete(JOBS + "/{job_id}/content")
        def delete_content(request: Request, job_id: str) -> Response:
            """本人の非公開音声と本文を取り除き、保持中のジョブ状態を返す。"""
            return job_response(request, job_id, erase=True)

    return app


@contextmanager
def configured_service():
    """環境設定からアプリと単一ワーカーを構成し、終了時に所有資源を回収する。"""
    # 認証と依存の設定値を検証し、開設前に外部合成を呼ばない。
    tokens = {consumer: os.environ["TTS_" + consumer.upper() + "_TOKEN"] for consumer in ("ll", "novel")}
    if len(set(tokens.values())) != 2 or any(not re.fullmatch(r"[!-~]{20,256}", token) for token in tokens.values()):
        raise ValueError("invalid_client_tokens")
    revision = os.environ["TTS_PROFILE_REVISION"]
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", revision):
        raise ValueError("invalid_profile_revision")
    voices = set(os.getenv("TTS_VOICES", "Ono_Anna,Vivian,Ryan").split(","))
    if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", voice) for voice in voices):
        raise ValueError("invalid_voices")
    work_dir = Path(os.environ["TTS_WORK_DIR"]).resolve(strict=True)
    provider_kind = os.environ["TTS_PROVIDER"]
    ffmpeg = os.getenv("TTS_FFMPEG", "ffmpeg")
    wav_rate = int(os.getenv("TTS_LL_WAV_RATE", "24000"))
    max_pending = int(os.getenv("TTS_MAX_PENDING", "2048"))
    batch_seconds = int(os.getenv("TTS_BATCH_SECONDS", "20"))
    if not (8_000 <= wav_rate <= 48_000 and 1 <= max_pending <= 100_000 and 1 <= batch_seconds <= 30):
        raise ValueError("invalid_service_limits")
    if provider_kind == "qwen":
        provider = QwenProvider(Path(os.environ["TTS_QWEN_EXECUTABLE"]), Path(os.environ["TTS_QWEN_MODEL_DIR"]))
    elif provider_kind == "runpod":
        provider = RunpodProvider(os.environ["TTS_RUNPOD_URL"], os.environ["TTS_RUNPOD_TOKEN"])
    else:
        raise ValueError("invalid_provider_kind")

    # 出力のプロファイルを固定し、HTTP 終了後にワーカーを停止してから DB を閉じる。
    profile = f"{provider_kind}/{revision}/pcm{wav_rate}-s16le-mono/opus24k-cbr-mono-v1"
    storage = os.getenv("TTS_STORAGE", "sqlite")
    if storage == "mysql":
        from .mysql_config import MysqlConfig, Retention, fingerprint_key
        from .mysql_store import MysqlStore

        store = MysqlStore(MysqlConfig.from_environment(), profile, max_pending,
                           Retention.from_environment(), fingerprint_key())
    elif storage == "sqlite":
        store = Store(Path(os.environ["TTS_DB_PATH"]).resolve(), profile, max_pending)
    else:
        raise ValueError("invalid_tts_storage")
    worker = Worker(store, provider, Encoder(ffmpeg, work_dir, wav_rate), batch_seconds)
    try:
        if storage == "mysql":
            app = create_app(tokens, voices, worker, store.erase_content)
            store.start_heartbeat(worker.stop)
        else:
            app = create_app(tokens, voices, worker)
        worker.thread.start()
        yield app, worker
    finally:
        worker.close()
        store.close()


def main() -> int:
    """専用 FastAPI プロセスを前景で起動し、HTTP とワーカーを順に終了する。"""
    with configured_service() as (app, _):
        uvicorn.run(app, host=os.getenv("TTS_HOST", "127.0.0.1"), port=int(os.getenv("TTS_PORT", "8765")),
                    access_log=False, proxy_headers=False, timeout_keep_alive=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
