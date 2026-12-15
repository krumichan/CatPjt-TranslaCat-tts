"""上流合成と手元の Opus 変換の区間制限を検査する。"""

import threading
import unittest
from unittest.mock import Mock, patch

from translacat_tts.contract import ClaimedJob
from translacat_tts.worker import Worker


class PlaybackDeadlineTest(unittest.TestCase):
    """遅い上流が正常完了した場合と、既に制限に達した場合を分ける。"""

    # 実機で観測した合成待ちと変換時間を単調時計で再現し、保存結果と呼出回数を返す。
    def run_job(self, consumer="novel", priority=1, deadline=90, synthesis=26.535, cancel=False):
        store, provider, encoder = Mock(), Mock(), Mock()
        worker = Worker(store, provider, encoder, 30)
        job = ClaimedJob("test", consumer, "テスト", "ja", "voice", 1000, priority, deadline * 1000)
        stopped = threading.Event()
        clock = [0.0]

        # 通信の待ち時間を進め、処理器が渡した制限時間も確認する。
        def synthesize(_job, window, _metrics):
            self.assertEqual(window.deadline, min(deadline, 30))
            clock[0] += synthesis
            if cancel:
                stopped.set()
            return b"wav"

        # FFmpeg の完了時刻で期限と取消の判定を再現する。
        def encode(_raw, _format, _speed, window):
            clock[0] += 3.486
            window.remaining()
            return b"encoded"

        provider.synthesize.side_effect = synthesize
        encoder.encode.side_effect = encode
        with patch("time.monotonic", side_effect=lambda: clock[0]), patch(
            "translacat_tts.worker.now_ms", side_effect=lambda: round(clock[0] * 1000)
        ):
            worker._run(job, stopped)

        provider.synthesize.assert_called_once()
        store.finish.assert_called_once()
        return store.finish.call_args.args[1:3], encoder.encode.call_count

    def test_slow_playback_can_finish_opus_without_a_second_synthesis(self):
        """音声取得が30秒以内なら、残る要求期限の中で変換できる。"""
        for priority in (0, 1):
            with self.subTest(priority=priority):
                self.assertEqual(self.run_job(priority=priority), ((b"encoded", None), 1))

    def test_playback_respects_request_and_existing_limits(self):
        """依頼期限、LL、バッチ、供給元の時限、取消を延長しない。"""
        self.assertEqual(self.run_job(deadline=30), ((None, "deadline_exceeded"), 1))
        self.assertEqual(self.run_job("ll", 0, 45), ((None, "segment_timeout"), 1))
        self.assertEqual(self.run_job(priority=2), ((None, "segment_timeout"), 1))
        self.assertEqual(self.run_job(synthesis=30.01), ((None, "segment_timeout"), 0))
        self.assertEqual(self.run_job(cancel=True), ((None, "cancelled"), 0))
