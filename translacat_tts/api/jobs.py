"""呼び出し元に合成受付、状態、音声と停止を公開する内部ルーター。"""

import hmac
import json
import re

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect

from ..contract import CONTENT_TYPES, MAX_PLAYBACK_ITEMS, MAX_PLAYBACK_TEXT, JobRequest, RequestError, now_ms
from ..jobs import SynthesisJobs
from ..registration import validate_tokens


JOBS = "/internal/v1/tts/jobs"
JOB_ID = re.compile(r"[a-f0-9]{32}")
KEY_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,128}")
MAX_BODY = 8192
ERROR_STATUS = {"idempotency_conflict": 409, "queue_full": 429}
RESPONSE_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


# トークンから利用者範囲を決め、本文や URL からの権限指定を受け付けない。
def _consumer(request: Request, tokens: dict[str, bytes]) -> str | None:
    # 単一の Bearer ヘッダーだけを照合し、重複するヘッダーから認証主体を選ばない。
    headers = request.headers.getlist("Authorization")
    if len(headers) == 1 and headers[0].startswith("Bearer "):
        provided = headers[0][7:].encode("latin-1")
        for consumer, token in tokens.items():
            if hmac.compare_digest(provided, token):
                return consumer
    return None


# 固定長の JSON リクエストを受け取り、宣言と実受信の長さが一致した本文を返す。
# 本文の形式・長さ・切断は RequestError の公開コードに変換する。
async def _read_body(request: Request) -> dict:
    # JSON と固定長のフレーミングを要求し、読み取りを始める前に受信量を決める。
    mime = request.headers.get("content-type", "").partition(";")[0]
    if mime.strip().lower() != "application/json" or request.headers.get("transfer-encoding"):
        raise RequestError("expected_json")
    lengths = request.headers.getlist("content-length")
    if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0]):
        raise RequestError("invalid_content_length")
    length = int(lengths[0])
    if not 0 < length <= MAX_BODY:
        raise RequestError("invalid_content_length")

    # 宣言された長さを超えたチャンクを保持しない。本文が揃ってから UTF-8 と JSON を解釈する。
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
        # デコードや通信の内部エラーを応答へ渡さず、呼び出し側が判定できるコードにする。
        raise RequestError("invalid_json") from None


# 応答や音声を中間キャッシュに保持させず、ブラウザーの種別推測を抑止する。
def json_response(data: dict | None, status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status, headers=RESPONSE_HEADERS)


# 利用者は認証済みの小説サービスに固定し、各文の冪等キーを別々に検証する。
def _playback_items(body: dict, accepted_ms: int, voices: set[str]) -> list[tuple[str, JobRequest]]:
    if not isinstance(body, dict) or set(body) != {"items"}:
        raise RequestError("invalid_playback_batch")
    items = body["items"]
    if not isinstance(items, list) or not 2 <= len(items) <= MAX_PLAYBACK_ITEMS:
        raise RequestError("invalid_playback_batch")

    # 通常の一文と同じ検証を通し、声・速度・入力上限を GPU 一回分に制限する。
    commands = []
    keys = set()
    for item in items:
        if not isinstance(item, dict):
            raise RequestError("invalid_playback_batch")
        key = item.get("key")
        if not isinstance(key, str) or not KEY_PATTERN.fullmatch(key) or key in keys:
            raise RequestError("invalid_idempotency_key")
        keys.add(key)
        fields = {name: value for name, value in item.items() if name != "key"}
        command = JobRequest.parse(fields, "novel", accepted_ms, voices)
        if command.language != "ja" or command.priority not in (0, 1):
            raise RequestError("invalid_playback_batch")
        commands.append((key, command))

    if (len({(cmd.voice, cmd.speed_milli) for _, cmd in commands}) != 1
            or len("\n".join(cmd.text for _, cmd in commands)) > MAX_PLAYBACK_TEXT):
        raise RequestError("invalid_playback_batch")
    return commands


def create_router(tokens: dict[str, str], voices: set[str] | dict[str, set[str]], jobs: SynthesisJobs) -> APIRouter:
    """認証範囲と起動時に登録された音声で操作を制限し、既存 HTTP 契約を公開する。"""
    # 直接注入時にも資格を照合し、起動後の外部の設定変更で権限を広げない。
    validate_tokens(tokens)
    allowed = {name: set(voices[name] if isinstance(voices, dict) else voices) for name in tokens}
    router = APIRouter()
    token_bytes = {consumer: token.encode("ascii") for consumer, token in tokens.items()}

    @router.get("/healthz")
    def health() -> JSONResponse:
        """受付ワーカーの稼働状態を返す。供給元やモデルを呼ばない。"""
        state = jobs.available()
        return json_response({"status": "ok" if state else "worker_unavailable"}, 200 if state else 503)

    @router.post(JOBS)
    async def submit(request: Request) -> JSONResponse:
        """単一区間を冪等に受付し、同じキーは既存ジョブの状態を返す。"""
        accepted_ms = now_ms()
        consumer = _consumer(request, token_bytes)
        if consumer is None:
            return json_response({"error": "unauthorized"}, 401)
        if not jobs.available():
            return json_response({"error": "worker_unavailable"}, 503)

        # 認証とワーカーの稼働を確認するまで本文を読まない。受理時刻は読込前なので、低速送信も合成時限に含まれる。
        # 受付は短い DB トランザクションだけを待ち、供給元の実行は別ワーカーに渡す。
        try:
            keys = request.headers.getlist("Idempotency-Key")
            if len(keys) != 1 or not KEY_PATTERN.fullmatch(keys[0]):
                raise RequestError("invalid_idempotency_key")
            command = JobRequest.parse(await _read_body(request), consumer, accepted_ms, allowed[consumer])
            state, duplicate = await run_in_threadpool(jobs.submit, consumer, keys[0], command, accepted_ms)
        except RequestError as failure:
            error = str(failure)
            return json_response({"error": error}, ERROR_STATUS.get(error, 400))
        return json_response(state, 200 if duplicate else 202)

    async def submit_playback_batch(request: Request) -> JSONResponse:
        """小説の日本語再生を一括受付し、既存の照会・取消・音声取得用 ID を文ごとに返す。"""
        accepted_ms = now_ms()
        consumer = _consumer(request, token_bytes)
        if consumer is None:
            return json_response({"error": "unauthorized"}, 401)
        if consumer != "novel":
            return json_response({"error": "forbidden"}, 403)
        if not jobs.available() or not jobs.can_group_playback:
            return json_response({"error": "playback_batch_unavailable"}, 503)

        # 入力全体の検査と一取引内の受付が済むまで部分的な実行を許可しない。
        try:
            commands = _playback_items(await _read_body(request), accepted_ms, allowed[consumer])
            items, duplicate = await run_in_threadpool(jobs.submit_playback_batch, commands, accepted_ms)
        except RequestError as failure:
            error = str(failure)
            return json_response({"error": error}, ERROR_STATUS.get(error, 400))
        return json_response({"items": items}, 200 if duplicate else 202)

    # 未登録の小説専用操作は公開しない。登録時は既存の認証と 403 判定を維持する。
    if "novel" in token_bytes:
        router.add_api_route(JOBS + "/batch", submit_playback_batch, methods=["POST"])

    # 検索と停止に同じ所有者条件を使い、別利用者のジョブを公開しない。
    # 認証済み利用者のジョブを返す。取消と消去を指定した場合は永続状態を更新し、音声は成功かつ取得可能な場合だけ返す。
    def job_response(request: Request, job_id: str, *, audio: bool = False, cancel: bool = False,
                     erase: bool = False) -> Response:
        consumer = _consumer(request, token_bytes)
        if consumer is None:
            return json_response({"error": "unauthorized"}, 401)
        if not JOB_ID.fullmatch(job_id):
            return json_response({"error": "not_found"}, 404)

        # 本人のストア操作が成立してからメモリ上の合成を止める。別利用者の試行に取消を送らない。
        if erase and not jobs.erase(consumer, job_id):
            return json_response({"error": "not_found"}, 404)
        if cancel:
            jobs.cancel(consumer, job_id)

        # 取消や消去の後に可視な状態を読み直し、処理前の状態を応答しない。
        mode = request.headers.get("x-novel-delivery")
        direct = (consumer == "novel" and mode in ("head", "commit")
                  and not (audio or cancel or erase) and request.method == "GET")
        if direct:
            state = jobs.playback_status(job_id, mode == "commit")
        else:
            state = jobs.status(consumer, job_id)
        if state is None:
            return json_response({"error": "not_found"}, 404)
        # 成功した先頭の確定済み Opus だけを同じ応答で返す。既存の照会は JSON を維持する。
        if direct and state["state"] == "succeeded" and not state["cancel_requested"] and state["format"] == "opus":
            data = jobs.audio(consumer, job_id)
            if data is not None:
                headers = {
                    **RESPONSE_HEADERS,
                    "X-Novel-Job": job_id,
                    "X-Novel-Cache": "hit" if state["cache_hit"] else "miss",
                }
                return Response(data, media_type=CONTENT_TYPES["opus"], headers=headers)
        if not audio:
            return json_response(state)

        # 成功でも音声が失効または削除済みの場合がある。ジョブ未存在と区別して現在状態付きの 409 を返す。
        data = jobs.audio(consumer, job_id) if state["state"] == "succeeded" else None
        if data is None:
            return json_response({"error": "audio_unavailable", "state": state["state"]}, 409)
        return Response(data, media_type=CONTENT_TYPES[state["format"]], headers=RESPONSE_HEADERS)

    @router.get(JOBS + "/{job_id}")
    def lookup(request: Request, job_id: str) -> Response:
        """本人のジョブと試行ごとの計測値を取得する。"""
        return job_response(request, job_id)

    @router.get(JOBS + "/{job_id}/audio")
    def download(request: Request, job_id: str) -> Response:
        """本人の確定オーディオをバイナリで取得する。"""
        return job_response(request, job_id, audio=True)

    @router.delete(JOBS + "/{job_id}")
    def cancel(request: Request, job_id: str) -> Response:
        """待機ジョブを取り消し、実行中の場合は停止要求を記録する。"""
        return job_response(request, job_id, cancel=True)

    if jobs.can_erase:
        @router.delete(JOBS + "/{job_id}/content")
        def delete_content(request: Request, job_id: str) -> Response:
            """本人の非公開音声と本文を取り除き、保持中のジョブ状態を返す。"""
            return job_response(request, job_id, erase=True)

    return router
