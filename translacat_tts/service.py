"""運用コマンドから FastAPI を前景起動する互換エントリーポイント。"""

import logging
import os

import uvicorn

from .api.jobs import JOBS
from .app import create_app
from .runtime import configured_service
from .worker import Worker

__all__ = ['JOBS', 'create_app', 'configured_service', 'main']


class WorkerServer(uvicorn.Server):
    """受付と合成の寿命を揃え、ワーカー停止時にはプロセス監督側へ復旧を任せる。"""

    def __init__(self, config: uvicorn.Config, worker: Worker):
        super().__init__(config)
        self.worker = worker
        self.worker_failed = False

    async def on_tick(self, counter: int) -> bool:
        """通常停止を優先し、合成スレッドが消えた場合は HTTP 受付も終了する。"""
        if await super().on_tick(counter):
            return True
        if self.worker.thread.is_alive():
            return False

        # 古い接続や失効リースを再利用しない。再起動後も既存の取得時検査で二重実行を防ぐ。
        self.worker_failed = True
        logging.error("TTS worker exited, shutting down the HTTP server")
        return True


def main() -> int:
    """専用 FastAPI プロセスを前景で起動し、HTTP とワーカーを順に終了する。"""
    # 構成済みの資源を HTTP の提供中だけ保持し、HTTP 停止を待ってワーカーとストアを回収する。
    with configured_service() as (app, worker):
        config = uvicorn.Config(
            app,
            host=os.getenv("TTS_HOST", "127.0.0.1"),
            port=int(os.getenv("TTS_PORT", "8765")),
            access_log=False,
            proxy_headers=False,
            timeout_keep_alive=5
        )
        server = WorkerServer(config, worker)
        server.run()

    return 1 if server.worker_failed or not server.started else 0


if __name__ == "__main__":
    raise SystemExit(main())
