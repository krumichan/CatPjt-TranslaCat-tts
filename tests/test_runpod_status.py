"""受付済み Runpod ジョブの一時的な照会障害と再試行の境界を検証する。"""

import base64
import io
import json
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from translacat_tts.contract import ClaimedJob, ProviderError, ProviderMetrics, WorkWindow, now_ms
from translacat_tts.providers import RunpodProvider


class RunpodStatusTest(unittest.TestCase):
    """再試行しても生成依頼は一度だけ送信される。"""

    def setUp(self):
        """偽の Runpod と有効な実行 ID を使うローカル試行を用意する。"""
        self.provider = RunpodProvider("http://127.0.0.1:1", "test-token", poll_seconds=0)
        self.job = ClaimedJob("local-job", "novel", "猫が鳴いた。", "ja", "test", 1000, 0, now_ms() + 5000)
        self.window = WorkWindow(time.monotonic() + 5, threading.Event())
        self.metrics = ProviderMetrics()

    # HTTP 応答を読み取る経路を通し、外部ネットワークには接続しない。
    @staticmethod
    def _reply(**payload):
        return io.BytesIO(json.dumps(payload).encode())

    # 呼び出し先と順序を検証するため、認証情報を含まないメソッドとパスだけを取り出す。
    @staticmethod
    def _calls(opener):
        return [
            (request.get_method(), request.selector)
            for request in (call.args[0] for call in opener.call_args_list)
        ]

    def test_status_recovers_after_http_and_transport_failures(self):
        """一時的な HTTP 障害とタイムアウトが続いても同じ ID を追跡する。"""
        responses = [
            self._reply(id="known-id", status="IN_QUEUE"),
            HTTPError("", 503, "", {}, None),
            TimeoutError(),
            self._reply(status="COMPLETED", output={"wav_base64": base64.b64encode(b"audio").decode()}),
        ]

        # 合成の登録から完了までを一度実行し、照会だけが再送されたことを確認する。
        with patch.object(self.provider._http, "open", side_effect=responses) as opener:
            audio = self.provider.synthesize(self.job, self.window, self.metrics)
        self.assertEqual(audio, b"audio")
        self.assertEqual(self._calls(opener), [("POST", "/run")] + [("GET", "/status/known-id")] * 3)

    def test_permanent_status_error_cancels_without_retry(self):
        """権限拒否後は照会を繰り返さず、受付済みの実行を取り消す。"""
        responses = [
            self._reply(id="known-id", status="IN_QUEUE"),
            HTTPError("", 403, "", {}, None),
            self._reply(status="CANCELLED"),
        ]

        # 従来と同じ失敗コードで終了し、一度だけ取消を送信する。
        with patch.object(self.provider._http, "open", side_effect=responses) as opener:
            with self.assertRaisesRegex(ProviderError, "^runpod_unavailable$"):
                self.provider.synthesize(self.job, self.window, self.metrics)
        self.assertEqual(
            self._calls(opener),
            [("POST", "/run"), ("GET", "/status/known-id"), ("POST", "/cancel/known-id")],
        )

    def test_status_retry_limit_cancels_known_job(self):
        """一時障害が続く場合も最大照会回数に達した時点で終了する。"""
        responses = [
            self._reply(id="known-id", status="IN_QUEUE"),
            TimeoutError(),
            TimeoutError(),
            TimeoutError(),
            self._reply(status="CANCELLED"),
        ]

        # 照会を打ち切った後に既知の実行を取り消し、再度生成しない。
        with patch.object(self.provider._http, "open", side_effect=responses) as opener:
            with self.assertRaisesRegex(ProviderError, "^runpod_unavailable$"):
                self.provider.synthesize(self.job, self.window, self.metrics)
        self.assertEqual(
            self._calls(opener),
            [("POST", "/run")] + [("GET", "/status/known-id")] * 3 + [("POST", "/cancel/known-id")],
        )

    def test_not_found_preserves_local_deadline_and_cleanup(self):
        """受付済み ID の 404 を再送せず、応答内での時限切れも別に保存する。"""
        for receive_at, expected in ((82.0, "runpod_unavailable"), (88.0, "deadline_exceeded")):
            with self.subTest(receive_at=receive_at):
                clock = [0.0]
                window = WorkWindow(88.0, threading.Event(), submission_deadline=83.0)

                # 同じ照会で 404 を返し、ちょうど時限に着いた応答だけをローカル失効にする。
                def open_request(request, timeout):
                    if request.get_method() == "GET":
                        clock[0] = receive_at
                        raise HTTPError("", 404, "", {}, None)
                    if request.selector == "/run":
                        return self._reply(id="known-id", status="IN_QUEUE")
                    return self._reply(status="CANCELLED")

                with (
                    patch("time.monotonic", side_effect=lambda: clock[0]),
                    patch.object(self.provider._http, "open", side_effect=open_request) as opener,
                    self.assertRaisesRegex(ProviderError, f"^{expected}$"),
                ):
                    self.provider.synthesize(self.job, window, self.metrics)

                self.assertEqual(self._calls(opener), [
                    ("POST", "/run"), ("GET", "/status/known-id"), ("POST", "/cancel/known-id"),
                ])

    def test_status_decode_failure_shares_existing_attempt_budget(self):
        """壊れた JSON と UTF-8 の後も、同じ ID の三回目の照会で音声を回収する。"""
        responses = [
            self._reply(id="known-id", status="IN_PROGRESS", delayTime=58_635),
            io.BytesIO(b'{"detail":"secret-body'),
            io.BytesIO(bytes([255])),
            self._reply(status="COMPLETED", output={"wav_base64": "YXVkaW8="}),
        ]

        # 本文を含む解析エラーを起こし、再送先と記録の両方を確認する。
        with (
            patch.object(self.provider._http, "open", side_effect=responses) as opener,
            self.assertLogs("translacat_tts.providers", "WARNING") as events,
        ):
            audio = self.provider.synthesize(self.job, self.window, self.metrics)

        self.assertEqual(audio, b"audio")
        self.assertEqual(self.metrics.provider_queue_ms, 58_635)
        self.assertEqual(self._calls(opener), [("POST", "/run")] + [("GET", "/status/known-id")] * 3)
        self.assertEqual([event.getMessage() for event in events.records], [
            "tts_runpod_failure operation=status phase=execution cause=malformed_json "
            f"attempt={attempt} outcome=retryable" for attempt in (1, 2)
        ])

    def test_invalid_ack_is_not_resubmitted(self):
        """受付結果の解析失敗は課金要求を再送せず、外部には従来のコードだけを返す。"""
        with (
            patch.object(self.provider._http, "open", return_value=io.BytesIO(b'{"id":"secret')) as opener,
            self.assertLogs("translacat_tts.providers", "WARNING") as events,
            self.assertRaisesRegex(ProviderError, "^runpod_unavailable$"),
        ):
            self.provider.synthesize(self.job, self.window, self.metrics)

        self.assertEqual(self._calls(opener), [("POST", "/run")])
        self.assertEqual([event.getMessage() for event in events.records], [
            "tts_runpod_failure operation=run phase=submission cause=malformed_json attempt=1 outcome=stop",
        ])

    def test_mixed_failure_limit_and_cleanup_are_private(self):
        """異なる障害を合算して三回で停止し、取消失敗も本文・URL・認証情報なしで残す。"""
        responses = [
            self._reply(id="known-id", status="IN_QUEUE"),
            HTTPError("https://private.invalid", 503, "secret-status", {}, None),
            TimeoutError("secret-network"),
            io.BytesIO(b'{"source":"secret-body'),
            OSError("secret-cancel"),
        ]

        with (
            patch.object(self.provider._http, "open", side_effect=responses) as opener,
            self.assertLogs("translacat_tts.providers", "WARNING") as events,
            self.assertRaisesRegex(ProviderError, "^runpod_unavailable$"),
        ):
            self.provider.synthesize(self.job, self.window, self.metrics)

        self.assertEqual(
            self._calls(opener),
            [("POST", "/run")] + [("GET", "/status/known-id")] * 3 + [("POST", "/cancel/known-id")],
        )
        self.assertCountEqual([event.getMessage() for event in events.records], [
            "tts_runpod_failure operation=status phase=queue cause=http_503 attempt=1 outcome=retryable",
            "tts_runpod_failure operation=status phase=queue cause=request_timeout attempt=2 outcome=retryable",
            "tts_runpod_failure operation=status phase=queue cause=malformed_json attempt=3 outcome=stop",
            "tts_runpod_failure operation=cancel phase=cleanup cause=request_transport attempt=1 outcome=stop",
        ])
        self.assertTrue(all(event.exc_info is None for event in events.records))

    def test_response_timeout_and_original_deadline_remain_distinct(self):
        """応答途中のタイムアウトで元の時限を超えた場合は次の照会を始めない。"""
        clock = [10.0]
        window = WorkWindow(11.0, threading.Event())

        # 受信中にだけ時計を進め、単一リクエストの制限と合成全体の時限を再現する。
        class DelayedBody(io.BytesIO):
            def read1(self, size=-1):
                clock[0] = 12.0
                raise TimeoutError("secret-body")

        responses = [
            self._reply(id="known-id", status="IN_QUEUE"),
            DelayedBody(),
            self._reply(status="CANCELLED"),
        ]
        with (
            patch("time.monotonic", side_effect=lambda: clock[0]),
            patch.object(self.provider._http, "open", side_effect=responses) as opener,
            self.assertLogs("translacat_tts.providers", "WARNING") as events,
            self.assertRaisesRegex(ProviderError, "^deadline_exceeded$"),
        ):
            self.provider.synthesize(self.job, window, self.metrics)

        self.assertEqual(
            self._calls(opener),
            [("POST", "/run"), ("GET", "/status/known-id"), ("POST", "/cancel/known-id")],
        )
        self.assertIn("cause=receive_timeout", events.records[0].getMessage())
        self.assertIn(
            "phase=queue cause=deadline_exceeded attempt=1 outcome=stop", events.records[1].getMessage(),
        )

    def test_remote_terminal_failure_does_not_log_handler_output_or_cancel(self):
        """確定した供給元の失敗は再送せず、応答に含まれるエラー本文を公開しない。"""
        responses = [
            self._reply(id="known-id", status="IN_PROGRESS"),
            self._reply(status="FAILED", error="secret-handler", output={"wav_base64": "secret-audio"}),
        ]
        with (
            patch.object(self.provider._http, "open", side_effect=responses) as opener,
            self.assertLogs("translacat_tts.providers", "WARNING") as events,
            self.assertRaisesRegex(ProviderError, "^runpod_job_failed$"),
        ):
            self.provider.synthesize(self.job, self.window, self.metrics)

        self.assertEqual(self._calls(opener), [("POST", "/run"), ("GET", "/status/known-id")])
        self.assertEqual([event.getMessage() for event in events.records], [
            "tts_runpod_failure operation=status phase=failed cause=runpod_job_failed attempt=1 outcome=stop",
        ])
