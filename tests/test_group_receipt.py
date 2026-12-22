"""受理済み日本語原文グループの受信期限と、再送しない契約を確認する。"""

import base64
import io
import threading
import unittest
import wave
from unittest.mock import Mock, patch

from translacat_tts.contract import ClaimedJob, ProviderError, validate_pcm
from translacat_tts.novel_split import split_sentences
from translacat_tts.providers import RunpodProvider
from translacat_tts.worker import Worker


# 三つの発声を無音で区切り、実装と同じ分割器で三つの WAV に戻せるようにする。
def _pcm():
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, 24_000, 0, "NONE", ""))
        tone = b"\x00\x10" * 12_000
        writer.writeframes(bytes(9_600).join([tone] * 3))
    return base64.b64encode(output.getvalue()).decode("ascii")


class GroupReceiptTest(unittest.TestCase):
    """通信を隔離し、待機・実行・受信・分割・変換を同じ単調時計で進める。"""

    # 受付から 327 ms 後に開始し、残り時間を再照会で更新しない。
    def _play(
        self, *, received=82.707, split_time=0, encode_time=0.2, stop=False, pending=False,
        remaining_ms=89_673, submission_ms=82_673,
    ):
        provider = RunpodProvider("http://127.0.0.1:1", "test", poll_seconds=0)
        worker = Worker(Mock(), provider, Mock(), 20, remote_queue=True)
        jobs = tuple(
            ClaimedJob(str(i), "novel", text, "ja", "voice", 1000, 0, 327 + remaining_ms)
            for i, text in enumerate(("白い猫。", "黒い犬。", "赤い鳥。"))
        )
        worker._active = {job.job_id: threading.Event() for job in jobs}
        clock = [0.0]
        calls = []
        submissions = []
        wav = _pcm()

        # 実測では待機と処理の合計は 81.691 秒。短い依頼だけ待機時間を縮める。
        queue_ms = 10_800 if remaining_ms <= 31_000 else 62_829

        def request(path, method, timeout, payload=None):
            """一つの ID の最終応答だけが遅れて届く。"""
            calls.append((method, path))
            if path == "/run":
                submissions.append((payload, timeout))
                return {"id": "known", "status": "IN_QUEUE"}
            if path == "/cancel/known":
                return {"status": "CANCELLED"}
            if not clock[0]:
                clock[0] = (queue_ms + 18_862) / 1000
                return {"status": "IN_PROGRESS"}

            clock[0] = received
            if round(clock[0] * 1000) >= submissions[0][0]["policy"]["ttl"]:
                raise ProviderError("runpod_unavailable")
            if stop:
                for job in jobs:
                    worker.cancel_active(job.job_id)
            if pending or stop:
                return {"status": "IN_PROGRESS"}
            return {
                "status": "COMPLETED", "delayTime": queue_ms, "executionTime": 18_862,
                "output": {"wav_base64": wav, "provider_cost_usd_micros": 19},
            }

        # 分割・変換ごとに新たな制限時間を発行しないことを確認する。
        def split(raw, texts):
            clock[0] += split_time
            return split_sentences(raw, texts)

        def encode(raw, output_format, speed, window):
            """各文の停止信号と共有期限を実際の変換処理の順で検査する。"""
            validate_pcm(raw)
            clock[0] += encode_time
            window.remaining()
            return b"opus"

        def convert(items):
            """時計を共有するため、この試験では変換だけを順番に実行する。"""
            for item in items:
                worker._convert(item)

        with (
            patch("time.monotonic", side_effect=lambda: clock[0]),
            patch("translacat_tts.worker.now_ms", side_effect=lambda: 327 + round(clock[0] * 1000)),
            patch("translacat_tts.providers.now_ms", return_value=327),
            patch("translacat_tts.worker.split_sentences", side_effect=split),
            patch.object(provider, "_request", side_effect=request),
            patch.object(worker._encoder, "encode", side_effect=encode),
            patch.object(worker, "_start_encoder", side_effect=convert),
        ):
            worker._run_group(jobs)

        # 呼出元の期限から変換・配信枠を引いた受付期限、GPU 実行上限、課金一件を維持する。
        self.assertEqual(len(submissions), 1)
        payload, timeout = submissions[0]
        self.assertEqual(timeout, 2.0)
        self.assertEqual(payload["input"]["deadline_ms"], 327 + submission_ms)
        receipt_ms = max(submission_ms, min(180_000, remaining_ms) - 2000)
        self.assertEqual(payload["policy"], {"executionTimeout": 30_000, "ttl": receipt_ms + 10_000})
        expected = [("POST", "/run"), ("GET", "/status/known"), ("GET", "/status/known")]
        if stop or pending:
            expected.append(("POST", "/cancel/known"))
        self.assertEqual(calls, expected)
        rows = [call.args for call in worker.store.finish.call_args_list]
        self.assertEqual([row[0] for row in rows], [job.job_id for job in jobs])
        return rows

    def test_completed_group_arrives_just_after_submission_window(self):
        """実測 82.707 秒で到着した三文を、追加の生成依頼なしで保存する。"""
        rows = self._play()
        self.assertEqual([row[1:3] for row in rows], [(b"opus", None)] * 3)
        self.assertEqual([row[4] for row in rows], [82_707] * 3)
        self.assertEqual([row[3].provider_cost_usd_micros for row in rows], [19, 0, 0])
        self.assertEqual(rows[0][3].provider_queue_ms, 62_829)
        self.assertEqual(rows[0][3].provider_execution_ms, 18_862)

    def test_split_crosses_submission_deadline(self):
        """受領後に分割中の時限を越えても、残りの予算で各文を変換できる。"""
        rows = self._play(received=82.5, split_time=0.207)
        self.assertEqual([row[1:3] for row in rows], [(b"opus", None)] * 3)

    def test_receipt_keeps_delivery_reserve(self):
        """受信、分割、変換のいずれで超過しても、配信用に残した 2 秒は使わない。"""
        for case in (
            {"received": 87.673}, {"received": 87.674}, {"split_time": 4.967}, {"encode_time": 4.967},
            {"received": 87.674, "pending": True},
        ):
            with self.subTest(case=case):
                rows = self._play(**case)
                self.assertEqual([row[1:3] for row in rows], [(None, "segment_timeout")] * 3)

    def test_cancel_during_receipt(self):
        """受信猶予中の全件取消は既存 ID だけを一度停止し、音声を保存しない。"""
        rows = self._play(stop=True)
        self.assertEqual([row[1:3] for row in rows], [(None, "cancelled")] * 3)

    def test_short_request_keeps_original_execution_window(self):
        """残り 32 秒未満は配信用 2 秒より従来の受付・実行時間を優先する。"""
        for remaining in (30_000, 31_000):
            with self.subTest(remaining=remaining):
                rows = self._play(
                    remaining_ms=remaining, submission_ms=30_000, received=29.875, encode_time=0.03125,
                )
                self.assertEqual([row[1:3] for row in rows], [(b"opus", None)] * 3)

    def test_receipt_never_exceeds_request_or_playback_limit(self):
        """受付からの絶対期限と、長い依頼に対するワーカーの上限を区別する。"""
        for remaining, ttl, received, error in (
            (30_000, 30_000, 30.0, "deadline_exceeded"),
            (31_000, 30_000, 30.0, "segment_timeout"),
            (31_000, 30_000, 31.0, "deadline_exceeded"),
            (89_673, 82_673, 89.673, "deadline_exceeded"),
            (200_000, 173_000, 178.0, "segment_timeout"),
        ):
            with self.subTest(remaining=remaining, received=received):
                rows = self._play(remaining_ms=remaining, submission_ms=ttl, received=received)
                self.assertEqual([row[1:3] for row in rows], [(None, error)] * 3)

    def test_restarted_worker_keeps_the_original_deadline(self):
        """初期化で旧 83 秒枠を超えても再受付なしで各文を確定する。"""
        # 180 秒の依頼が 327 ms 経過後に実行を開始する。変換・配信用に 7 秒を残す。
        rows = self._play(remaining_ms=179_673, submission_ms=172_673, received=109.2)

        self.assertEqual([row[1:3] for row in rows], [(b"opus", None)] * 3)
        self.assertEqual([row[3].provider_cost_usd_micros for row in rows], [19, 0, 0])
