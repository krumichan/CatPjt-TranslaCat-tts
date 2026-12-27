"""個別合成の受付・復元・消去。本人との対応は呼出側だけが保持する。"""

import re

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from ..contract import JobRequest, RequestError, now_ms
from ..mysql_store import MysqlStore
from ..worker import Worker
from .jobs import ERROR_STATUS, _consumer, _read_body, json_response


PRIVATE = "/internal/v1/tts/private/jobs"
HANDLE = re.compile(r"p1\.(ll|novel)\.[0-9]{13}\.[a-f0-9]{32}")
OPERATION = re.compile(r"[a-f0-9]{32}")


# 認証主体はヘッダーのキーから選ばない。別主体のキーや重複ヘッダーを拒否する。
def _handle(request: Request, consumer: str) -> str:
    keys = request.headers.getlist("Idempotency-Key")
    match = HANDLE.fullmatch(keys[0]) if len(keys) == 1 else None
    if not match or match[1] != consumer:
        raise RequestError("invalid_private_handle")
    return keys[0]


def register_private(
    app: FastAPI, tokens: dict[str, str], voices: dict[str, set[str]], store: MysqlStore, worker: Worker,
) -> None:
    """設定を有効にした MySQL 環境だけに個別の経路を登録する。旧サーバーへの送信は 404 になる。"""
    credentials = {name: token.encode("ascii") for name, token in tokens.items()}
    allowed = {name: set(voices[name]) for name in tokens}

    @app.post(PRIVATE)
    async def submit(request: Request) -> JSONResponse:
        """呼出側が送信前に保存したキーで一件を登録し、通常の再生 API 用 ID を返す。"""
        accepted = now_ms()
        consumer = _consumer(request, credentials)
        if consumer is None:
            return json_response({"error": "unauthorized"}, 401)
        if not worker.thread.is_alive():
            return json_response({"error": "worker_unavailable"}, 503)

        # 公開用のバッチを個人の消去対象に含めない。音声や時限は既存の単発契約を使う。
        try:
            handle = _handle(request, consumer)
            body = await _read_body(request)
            command = JobRequest.parse(body, consumer, accepted, allowed[consumer])
            if body.get("mode") == "batch":
                raise RequestError("invalid_mode")
            job_id, duplicate = await run_in_threadpool(
                store.submit_private, consumer, handle, command, accepted,
            )
        except RequestError as failure:
            error = str(failure)
            code = 409 if error in ("private_closed", "private_window_closed") else ERROR_STATUS.get(error, 400)
            return json_response({"error": error}, code)

        # コミット後に一度だけ通知する。応答が失われても GET で同じ ID を取り戻せる。
        if not duplicate:
            worker.notify()
        return json_response({"consumer": consumer, "job_id": job_id}, 200 if duplicate else 202)

    @app.get(PRIVATE)
    def recover(request: Request) -> JSONResponse:
        """保存済みキーだけで復元する。未検出は消去成功を示さない。"""
        consumer = _consumer(request, credentials)
        if consumer is None:
            return json_response({"error": "unauthorized"}, 401)
        try:
            job_id = store.find_private(consumer, _handle(request, consumer))
        except RequestError as failure:
            return json_response({"error": str(failure)}, 400)
        if not job_id:
            return json_response({"error": "not_found"}, 404)
        return json_response({"consumer": consumer, "job_id": job_id}, 200)

    @app.delete(PRIVATE + "/content")
    @app.get(PRIVATE + "/content")
    def deletion(request: Request) -> JSONResponse:
        """DELETE は以降の受付を止める。GET は同じ操作の停止印と実物の消去を確認する。"""
        consumer = _consumer(request, credentials)
        if consumer is None:
            return json_response({"error": "unauthorized"}, 401)
        operations = request.headers.getlist("X-TTS-Deletion-Id")
        if len(operations) != 1 or not OPERATION.fullmatch(operations[0]):
            return json_response({"error": "invalid_operation"}, 400)

        # 取消しは所有者の消去が確定した後だけ通知する。実行中は完了を保留する。
        erase = request.method == "DELETE"
        try:
            handle = _handle(request, consumer)
            result = store.private_deletion(consumer, handle, operations[0], erase=erase)
        except RequestError as failure:
            error = str(failure)
            return json_response({"error": error}, 400 if error == "invalid_private_handle" else 409)
        if result is None:
            return json_response({"error": "not_found"}, 404)
        job_id, complete = result
        if erase and not complete:
            worker.cancel_active(job_id)

        # 検証用の対応情報に本文・利用者 ID・資格は含めない。
        return json_response({
            "version": "private-v1", "consumer": consumer, "handle": handle,
            "job_id": job_id, "operation_id": operations[0], "complete": complete,
        }, 200 if complete else 202)
