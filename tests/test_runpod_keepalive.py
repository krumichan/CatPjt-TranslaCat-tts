"""隔離 HTTP/1.1 サーバーで再生区間ごとの接続数と再送の境界を検証する。"""

import base64
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from translacat_tts.contract import ClaimedJob, ProviderError, ProviderMetrics, WorkWindow, now_ms
from translacat_tts.providers import RunpodProvider


class _Handler(BaseHTTPRequestHandler):
    """実際に受け付けた TCP 接続ごとに送信経路を記録する。"""

    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.trace = []
        self.server.connections.append(self.trace)

    def log_message(self, *args):
        pass

    # 応答を読み切れる長さに固定し、接続終了と無通知の切断を切り替える。
    def _reply(self, status, payload, *, close=False):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        if close:
            self.send_header("Connection", "close")
        if status == 307:
            self.send_header("Location", "/unexpected")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.trace.append(self.path)
        data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path != "/run":
            self._reply(200, {"status": "CANCELLED"})
            return

        # 受付結果が不明な場合と、ID 確定後に接続が切れる場合を分ける。
        if self.server.mode == "lost":
            self.close_connection = True
            return
        job = json.loads(data)["input"]["job_id"]
        self._reply(200, {"status": "IN_QUEUE", "id": job}, close=self.server.mode == "close")
        if self.server.mode == "stale":
            self.close_connection = True

    def do_GET(self):
        self.trace.append(self.path)
        count = self.server.polls.get(self.path, 0) + 1
        self.server.polls[self.path] = count
        if self.server.mode == "oversize":
            self._reply(200, {"data": "x" * 66000}, close=True)
        elif self.server.mode == "cancel":
            self.server.cancelled.set()
            self._reply(200, {"status": "IN_PROGRESS"})
        elif self.server.mode == "redirect":
            self._reply(307, {})
        elif self.server.mode == "broken" or (self.server.mode == "once" and count == 1):
            self.close_connection = True
        elif count == 1:
            self._reply(200, {"status": "IN_PROGRESS"})
        else:
            audio = base64.b64encode(self.path.split("/")[-1].encode()).decode()
            self._reply(200, {"status": "COMPLETED", "output": {"wav_base64": audio}})


class RunpodKeepAliveTest(unittest.TestCase):
    """既存の受付・照会・取消契約を維持して接続を再利用する。"""

    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.connections = []
        self.server.polls = {}
        self.server.mode = "ok"
        self.server.cancelled = threading.Event()
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(self.server.shutdown)
        self.provider = RunpodProvider(f"http://127.0.0.1:{self.server.server_port}", "test", 0.01)

    # ローカルで作った ID を音声代わりに受信し、異なる要求の混在も検出する。
    def _play(self, job_id="one", consumer="novel", priority=0):
        job = ClaimedJob(job_id, consumer, "試験", "ja", "test", 1000, priority, now_ms() + 5000)
        window = WorkWindow(time.monotonic() + 5, self.server.cancelled)
        return self.provider.synthesize(job, window, ProviderMetrics())

    def test_reuses_only_within_one_playback(self):
        """再生・先読みそれぞれの受付と照会二回に対して接続は一本ずつ。"""
        for priority, job_id in enumerate(("one", "two")):
            self.assertEqual(self._play(job_id, priority=priority), job_id.encode())

        self.assertEqual(self.server.connections, [
            ["/run", "/status/one", "/status/one"],
            ["/run", "/status/two", "/status/two"],
        ])

    def test_parallel_playback_keeps_connections_private(self):
        """同じ供給元を並行利用しても区間ごとに ID と接続を分離する。"""
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(self._play, ("one", "two"))), [b"one", b"two"])

        self.assertCountEqual(self.server.connections, [
            ["/run", "/status/one", "/status/one"],
            ["/run", "/status/two", "/status/two"],
        ])

    def test_ll_and_batch_keep_independent_requests(self):
        """LL とバッチの従来の通信経路を変えない。"""
        self.assertEqual(self._play(consumer="ll"), b"one")
        self.assertEqual(self._play("two", priority=2), b"two")

        self.assertEqual(self.server.connections, [
            ["/run"], ["/status/one"], ["/status/one"],
            ["/run"], ["/status/two"], ["/status/two"],
        ])

    def test_close_or_stale_connection_resumes_polling(self):
        """明示的な終了と無通知の切断の双方で受付済み ID だけを追跡する。"""
        for mode in ("close", "stale", "once"):
            with self.subTest(mode=mode):
                self.server.mode = mode
                self.server.connections.clear()
                self.assertEqual(self._play(mode), mode.encode())

                self.assertEqual(len(self.server.connections), 2)
                self.assertEqual(sum(self.server.connections, []), ["/run"] + [f"/status/{mode}"] * 2)

    def test_no_resubmit_on_lost_ack(self):
        """受付後の応答消失で有料要求を再送しない。"""
        self.server.mode = "lost"
        with self.assertRaisesRegex(ProviderError, "^runpod_unavailable$"):
            self._play()

        self.assertEqual(self.server.connections, [["/run"]])

    def test_bounded_get_retry_and_no_redirect(self):
        """切断は三回まで、転送は追跡せず、どちらも既知 ID を一度だけ取り消す。"""
        for mode, limit in (("broken", 3), ("redirect", 1)):
            with self.subTest(mode=mode):
                self.server.mode = mode
                self.server.connections.clear()
                with self.assertRaisesRegex(ProviderError, "^runpod_unavailable$"):
                    self._play()

                paths = ["/run"] + ["/status/one"] * limit + ["/cancel/one"]
                self.assertEqual(sum(self.server.connections, []), paths)

    def test_cancel_or_oversized_body_closes_playback_connection(self):
        """取消と応答上限超過では照会を止め、新規接続で一度だけ取り消す。"""
        for mode, reason in (("oversize", "invalid_runpod_response"), ("cancel", "cancelled")):
            with self.subTest(mode=mode), patch("translacat_tts.providers.MAX_AUDIO_BYTES", 32):
                self.server.mode = mode
                self.server.connections.clear()
                with self.assertRaisesRegex(ProviderError, f"^{reason}$"):
                    self._play(mode)

                self.assertEqual(self.server.connections, [
                    ["/run", f"/status/{mode}"], [f"/cancel/{mode}"],
                ])

    def test_expired_job_does_not_submit(self):
        """受付前の失効では一件も送信しない。"""
        job = ClaimedJob("one", "novel", "試験", "ja", "test", 1000, 0, now_ms())
        expired = WorkWindow(time.monotonic() - 1, threading.Event())
        with self.assertRaisesRegex(ProviderError, "^deadline_exceeded$"):
            self.provider.synthesize(job, expired, ProviderMetrics())

        self.assertEqual(self.server.connections, [])

    def test_production_uses_verified_https_only(self):
        """本番の接続は既定の TLS 検証を使い、許可先以外は接続前に拒否する。"""
        for base in ("http://api.runpod.ai/v2/abc", "https://api.runpod.ai.other.invalid/v2/abc"):
            with self.assertRaises(ValueError):
                RunpodProvider(base, "test")

        # ソケットを開かず本番ホストと検証設定を上書きしないことを確認する。
        self.provider = RunpodProvider("https://api.runpod.ai/v2/abc", "test")
        with patch("translacat_tts.providers.HTTPSConnection") as client:
            client.return_value.request.side_effect = TimeoutError()
            with self.assertRaisesRegex(ProviderError, "^runpod_unavailable$"):
                self._play()
            client.assert_called_once_with("api.runpod.ai", None)
            client.return_value.request.assert_called_once()
