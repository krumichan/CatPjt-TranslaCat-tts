"""運用コマンドから FastAPI を前景起動する互換エントリーポイント。"""

import os

import uvicorn

from .api.jobs import JOBS
from .app import create_app
from .runtime import configured_service

__all__ = ['JOBS', 'create_app', 'configured_service', 'main']


def main() -> int:
    """専用 FastAPI プロセスを前景で起動し、HTTP とワーカーを順に終了する。"""
    # 構成済みの資源を HTTP の提供中だけ保持し、HTTP 停止を待ってワーカーとストアを回収する。
    with configured_service() as (app, _):
        uvicorn.run(
            app,
            host=os.getenv("TTS_HOST", "127.0.0.1"),
            port=int(os.getenv("TTS_PORT", "8765")),
            access_log=False,
            proxy_headers=False,
            timeout_keep_alive=5
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
