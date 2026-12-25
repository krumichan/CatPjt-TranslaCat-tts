"""合成操作を FastAPI に組み立てる。実行リソースは起動側が所持する。"""

from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .api.jobs import create_router, json_response
from .jobs import SynthesisJobs
from .ports import StoreUnavailable
from .worker import Worker


def create_app(tokens: dict[str, str], voices: set[str] | dict[str, set[str]], worker: Worker,
               erase_content: Callable[[str, str], bool] | None = None) -> FastAPI:
    """実行・保存を注入した内部 HTTP アプリを作成する。起動とワーカーの所有権は呼び出し元にある。"""
    app = FastAPI(title="TranslaCat TTS Internal", docs_url=None, redoc_url=None, openapi_url=None,
                  redirect_slashes=False)

    @app.exception_handler(StoreUnavailable)
    async def storage_unavailable(_request: Request, _error: StoreUnavailable) -> JSONResponse:
        """DB エラーの本文や接続情報を出さず、一時的な受付停止を通知する。"""
        return json_response({"error": "store_unavailable"}, 503)

    app.include_router(create_router(tokens, voices, SynthesisJobs(worker, erase_content)))
    return app
