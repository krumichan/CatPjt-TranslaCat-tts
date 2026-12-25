"""小説再生で Runpod の待機、実行、変換と呼出側の期限を区別する。"""

import base64
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from translacat_tts.contract import ClaimedJob, ProviderError
from translacat_tts.runtime import configured_service


class RunpodPlaybackTest(unittest.TestCase):
    """実際の組み立てで通信・保存・変換を隔離し、単調時計で遅延を再現する。"""

    # 受理は一度だけ行い、待機を含む応答時間と停止時点を指定する。
    def _play(
        self, elapsed, *, consumer="novel", priority=0, deadline=89.435, stop=False,
        queue=0, encode_seconds=3.486, cancel_encoding=False, enforce_provider_ttl=False,
    ):
        settings = SimpleNamespace(
            provider_kind="runpod", revision="test", wav_rate=24000, max_pending=8,
            ffmpeg="ffmpeg", work_dir=".", batch_seconds=20, tokens={consumer: "mock-isolation-test-token"},
            voices={consumer: {"test"}},
        )
        environment = {
            "TTS_STORAGE": "sqlite", "TTS_DB_PATH": ":memory:",
            "TTS_RUNPOD_URL": "http://127.0.0.1:1", "TTS_RUNPOD_TOKEN": "test",
        }
        clock = [0.0]
        cancelled = threading.Event()
        job = ClaimedJob("0" * 32, consumer, "試験", "ja", "test", 1000, priority, round(deadline * 1000))
        calls = []
        policies = []

        # 実行待ちと処理中を同じ ID で照会する。取消時もこの ID だけを停止する。
        def request(path, method, timeout, payload=None):
            calls.append((method, path))
            if path == "/run":
                policies.append(payload["policy"])
                return {"id": "known", "status": "IN_QUEUE"}
            if path == "/cancel/known":
                return {"status": "CANCELLED"}
            self.assertEqual(path, "/status/known")
            if clock[0] < queue:
                clock[0] += min(1.0, queue - clock[0])
                return {"status": "IN_QUEUE"}
            clock[0] = elapsed
            if enforce_provider_ttl and round(clock[0] * 1000) >= policies[0]["ttl"]:
                raise ProviderError("runpod_unavailable")
            if stop:
                cancelled.set()
                return {"status": "IN_PROGRESS"}
            return {"status": "COMPLETED", "output": {"wav_base64": base64.b64encode(b"wav").decode()}}

        # 既に観測した変換時間を進めて、残り時間があるときだけ保存を許可する。
        def encode(raw, audio_format, speed, window):
            clock[0] += encode_seconds
            if cancel_encoding:
                cancelled.set()
            window.remaining()
            return audio_format.encode()

        with (
            patch.dict("os.environ", environment),
            patch("translacat_tts.runtime.read_configuration", return_value=settings),
            patch("translacat_tts.runtime.Store"),
            patch("translacat_tts.runtime.create_app"),
            patch("threading.Thread.start"),
            configured_service() as (_, worker),
            patch("time.monotonic", side_effect=lambda: clock[0]),
            patch("translacat_tts.worker.now_ms", side_effect=lambda: round(clock[0] * 1000)),
            patch.object(worker.provider, "_request", side_effect=request),
        ):
            worker.provider._poll_seconds = 0
            worker._encoder = Mock(encode=Mock(side_effect=encode))
            worker._run(job, cancelled)

        # 受付の二重送信と保存結果の上書きを許さない。
        self.assertEqual(len(policies), 1)
        worker.store.finish.assert_called_once()
        return worker.store.finish.call_args.args[1:3], policies[0], calls

    def test_playback_waits_for_response_without_extending_gpu_execution(self):
        """30秒を超えて到着する正常な応答を、単一の実行で変換する。"""
        for priority in (0, 1):
            with self.subTest(priority=priority):
                result, policy, calls = self._play(30.553, priority=priority)

                self.assertEqual(result, (b"opus", None))
                self.assertEqual(policy["executionTimeout"], 30_000)
                self.assertGreater(policy["ttl"], 30_553)
                self.assertEqual(calls, [("POST", "/run"), ("GET", "/status/known")])

    def test_queue_wait_uses_remaining_playback_budget(self):
        """30秒の実行枠を保ち、同じジョブの応答を40秒や60秒の後も受け取る。"""
        for elapsed in (33.001, 52, 65):
            with self.subTest(elapsed=elapsed):
                # 残り89.435秒のうち変換と保存に7秒を残し、キューでの待機を再現する。
                result, policy, calls = self._play(elapsed, queue=elapsed - 5)

                self.assertEqual(result, (b"opus", None))
                self.assertEqual(policy["executionTimeout"], 30_000)
                self.assertEqual(policy["ttl"], 97_435)
                self.assertEqual(calls[0], ("POST", "/run"))
                self.assertGreater(len(calls), 2)
                self.assertEqual(set(calls[1:]), {("GET", "/status/known")})

    def test_encoding_uses_remaining_time_without_resubmitting(self):
        """合成済み音声を一度で変換する。実測の時間と長い待機の両方を再現する。"""
        for priority in (0, 1):
            for elapsed, encoding in ((26.516, 5.262), (65, 8)):
                with self.subTest(priority=priority, elapsed=elapsed):
                    result, policy, calls = self._play(
                        elapsed, priority=priority, encode_seconds=encoding,
                    )

                    self.assertEqual(result, (b"opus", None))
                    self.assertEqual(policy, {"executionTimeout": 30_000, "ttl": 97_435})
                    self.assertEqual(calls, [("POST", "/run"), ("GET", "/status/known")])

    def test_receipt_after_gpu_deadline_uses_the_existing_id(self):
        """旧 TTL の 82.435 秒を過ぎても受信と変換を残り時間で完了する。"""
        result, policy, calls = self._play(83.218, queue=73, enforce_provider_ttl=True)

        self.assertEqual(result, (b"opus", None))
        self.assertEqual(policy, {"executionTimeout": 30_000, "ttl": 97_435})
        self.assertEqual(calls.count(("POST", "/run")), 1)
        self.assertEqual(set(calls[1:]), {("GET", "/status/known")})

    def test_encoding_preserves_delivery_time_and_cancellation(self):
        """変換中も配信余裕と取消を尊重し、完了した供給元へ再度依頼しない。"""
        for deadline, elapsed, encoding in ((89.435, 82.4, 5.2), (60, 50, 8.1), (86400, 172, 6.1)):
            with self.subTest(deadline=deadline):
                result, _, calls = self._play(elapsed, deadline=deadline, encode_seconds=encoding)

                self.assertEqual(result, (None, "segment_timeout"))
                self.assertEqual(calls, [("POST", "/run"), ("GET", "/status/known")])

        result, _, calls = self._play(26.516, encode_seconds=6, cancel_encoding=True)

        self.assertEqual(result, (None, "cancelled"))
        self.assertEqual(calls, [("POST", "/run"), ("GET", "/status/known")])

    def test_queue_wait_honours_deadline_and_cancellation(self):
        """短い依頼期限と一件の最大占有時間を守り、既知の ID を一度だけ取り消す。"""
        for deadline, ttl_ms in ((60, 68_000), (86_400, 188_000)):
            with self.subTest(deadline=deadline):
                result, policy, calls = self._play(180, queue=179, deadline=deadline)

                self.assertEqual(result, (None, "segment_timeout"))
                self.assertEqual(policy, {"executionTimeout": 30_000, "ttl": ttl_ms})
                self.assertEqual(calls.count(("POST", "/cancel/known")), 1)

        result, _, calls = self._play(65, queue=60, stop=True)
        self.assertEqual(result, (None, "cancelled"))
        self.assertEqual(calls.count(("POST", "/cancel/known")), 1)

    def test_limits_and_cancellation(self):
        """依頼期限、取消、LL とバッチの実行上限を維持する。"""
        self.assertEqual(self._play(87.436)[0], (None, "segment_timeout"))
        self.assertEqual(self._play(30.553, deadline=30)[0], (None, "deadline_exceeded"))
        # 残り32秒なら実行枠は30秒。応答が枠外の時と、変換中に依頼が失効した時を区別する。
        self.assertEqual(self._play(30.553, deadline=32)[0], (None, "segment_timeout"))
        self.assertEqual(self._play(29.9, deadline=32)[0], (None, "deadline_exceeded"))
        self.assertEqual(self._play(30.553, consumer="ll")[0], (None, "segment_timeout"))
        self.assertEqual(self._play(20.001, priority=2)[0], (None, "segment_timeout"))

        result, _, calls = self._play(30.553, stop=True)
        self.assertEqual(result, (None, "cancelled"))
        self.assertEqual(calls.count(("POST", "/cancel/known")), 1)

    def test_cold_queue_with_extended_caller_budget(self):
        """再生の長い呼出期限なら再起動後の結果を同じ ID で回収する。"""
        for priority in (0, 1):
            with self.subTest(priority=priority):
                # 102 秒待機、22 秒実行を仮定する。GPU 実行は 30 秒で打ち切る。
                result, policy, calls = self._play(
                    124, queue=102, deadline=180, priority=priority, enforce_provider_ttl=True,
                )

                self.assertEqual(result, (b"opus", None))
                self.assertEqual(policy, {"executionTimeout": 30_000, "ttl": 188_000})
                self.assertEqual(calls.count(("POST", "/run")), 1)
                self.assertEqual(set(calls[1:]), {("GET", "/status/known")})
