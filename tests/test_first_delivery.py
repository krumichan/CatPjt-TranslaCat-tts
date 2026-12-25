"""小説の先頭文だけに適用する完了通知と既存 API の互換性。"""

import threading
import time
import unittest
from unittest.mock import Mock

from starlette.requests import Request

from translacat_tts.api.jobs import create_router
from translacat_tts.jobs import SynthesisJobs
from translacat_tts.worker import Worker


class FirstDeliveryTest(unittest.TestCase):
    """保存の競合時にも本人の確定済み音声だけを返す。"""

    def setUp(self):
        self.store = Mock()
        self.worker = Worker(self.store, Mock(), Mock(), 20)
        self.jobs = SynthesisJobs(self.worker, None)
        self.key = "c" * 32
        self.done = dict(job_id=self.key, format="opus", state="succeeded",
                         cache_hit=False, cancel_requested=False, deadline_ms=int(time.time()*1000)+5000)
        self.store.audio.return_value = b"verified"
        # 実際に登録できる二主体で、他主体からの先頭音声取得を検査する。
        router = create_router(
            {"novel": "mock-novel-isolation-token", "ll": "mock-listening-isolation-token"}, set(), self.jobs,
        )
        self.lookup = next(r.endpoint for r in router.routes if r.name == "lookup")

    def request(self, token=b"mock-novel-isolation-token", mode=b"head"):
        """公開 GET のハンドラーに認証済み要求と同じ形式で渡す。"""
        headers = [(b"authorization", b"Bearer " + token)]
        if mode:
            headers.append((b"x-novel-delivery", mode))
        return self.lookup(Request({"type": "http", "method": "GET", "headers": headers}), self.key)

    def test_opt_in(self):
        """小説以外・従来の照会には音声を載せず、別所有者には状態も渡さない。"""
        self.store.status.return_value = self.done
        self.assertEqual(self.request(b"bad").status_code, 401)
        self.assertEqual(self.request(b"mock-listening-isolation-token").media_type, "application/json")
        self.assertEqual(self.request(mode=None).media_type, "application/json")
        self.store.audio.assert_not_called()

        response = self.request()
        self.assertEqual(response.body, b"verified")
        self.assertEqual(response.headers["X-Novel-Job"], self.key)
        self.assertEqual(response.headers["X-Novel-Cache"], "miss")
        self.store.audio.assert_called_once_with("novel", self.key)

    def test_commit_during_status_read(self):
        """最初の状態読み出し中の確定通知を落とさず、その後の DB 状態を優先する。"""
        running = dict(self.done, state="running")

        def status(consumer, job_id):
            if self.store.status.call_count == 1:
                self.worker.signal_delivery(job_id)
                return running
            return self.done

        self.store.status.side_effect = status
        self.assertEqual(self.request().body, b"verified")
        self.assertEqual(self.store.status.call_count, 2)
        self.assertFalse(self.worker._delivery_waiters)

    def test_cancel_or_missing(self):
        """通知後の消去やキャンセルを音声に変えない。"""
        self.store.status.return_value = dict(self.done, cancel_requested=True)
        self.assertEqual(self.request().media_type, "application/json")
        self.store.status.return_value = None
        self.assertEqual(self.request().status_code, 404)
        self.store.audio.assert_not_called()

    def test_commit_wait(self):
        """変換中の通知は一度だけ返し、次の照会は保存完了で起こす。"""
        self.worker.provider_ready = Mock(return_value=True)
        self.store.status.return_value = dict(self.done, state="running")
        self.assertIn(b"provider_ready", self.request().body)
        self.assertEqual(self.store.status.call_count, 1)
        self.store.audio.assert_not_called()

        # 保存済みになるまで音声を渡さず、該当する待機だけを起こす。
        started = threading.Event()
        def status(consumer, job_id):
            started.set()
            if self.store.status.call_count == 2:
                return dict(self.done, state="running")
            return dict(self.done, cache_hit=True)

        self.store.status.side_effect = status
        def notify():
            started.wait(2)
            self.worker.signal_delivery(self.key)

        thread = threading.Thread(target=notify)
        thread.start()
        response = self.request(mode=b"commit")
        thread.join(2)
        self.assertEqual(response.body, b"verified")
        self.assertEqual(response.headers["X-Novel-Cache"], "hit")
        self.assertFalse(self.worker._delivery_waiters)

    def test_full_slots(self):
        """八枠使用中も通常照会を返し、他の登録を消さない。"""
        self.worker._delivery_waiters.update({str(i): threading.Event() for i in range(8)})
        self.store.status.return_value = dict(self.done, state="queued")
        self.assertEqual(self.request().media_type, "application/json")
        self.assertEqual(len(self.worker._delivery_waiters), 8)
        self.store.status.assert_called_once()
