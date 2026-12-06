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
