"""サービス本体が停止したワーカーを見逃さないことを確認する。"""

import unittest
from unittest.mock import Mock

import uvicorn

from translacat_tts.service import WorkerServer
from translacat_tts.ports import StoreUnavailable
from translacat_tts.worker import Worker


class WorkerSupervisionTest(unittest.IsolatedAsyncioTestCase):
    """通常の終了操作と、所有権を失ったワーカーの停止を区別する。"""

    async def test_store_outage_does_not_leave_a_living_http_server(self):
        """実スレッドが取得時にストアを失ったら、合成を起動せず HTTP も終了する。"""
        store, provider = Mock(), Mock()
        store.claim.side_effect = StoreUnavailable("test")
        worker = Worker(store, provider, Mock(), 1)
        server = WorkerServer(uvicorn.Config(app=Mock(), log_config=None), worker)

        # 検証失敗時も処理器を回収し、別の試験に影響させない。
        try:
            worker.thread.start()
            worker.thread.join(timeout=2)
            self.assertFalse(worker.thread.is_alive())
            self.assertTrue(await server.on_tick(1))
            self.assertTrue(server.worker_failed)
            provider.synthesize.assert_not_called()
        finally:
            worker.close()

    async def test_worker_exit_ends_http_service(self):
        """生きた HTTP プロセスが停止した処理器を隠さない。"""
        worker = Mock()
        server = WorkerServer(uvicorn.Config(app=Mock(), log_config=None), worker)

        # 処理器の停止前は待ち続け、停止したら監督側に異常終了を伝える。
        worker.thread.is_alive.return_value = True
        self.assertFalse(await server.on_tick(1))
        worker.thread.is_alive.return_value = False
        self.assertTrue(await server.on_tick(2))
        self.assertTrue(server.worker_failed)
        worker.thread.start.assert_not_called()

    async def test_requested_shutdown_is_not_a_failure(self):
        """通常停止に再起動のための異常コードを付けない。"""
        server = WorkerServer(uvicorn.Config(app=Mock(), log_config=None), Mock())
        server.should_exit = True

        self.assertTrue(await server.on_tick(1))
        self.assertFalse(server.worker_failed)
