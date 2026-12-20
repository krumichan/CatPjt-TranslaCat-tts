"""文単位の完了通知を保ち、遅い保存と変換を独立させる。"""

import threading
import unittest
from unittest.mock import Mock, patch

from tests.test_contract import tone
from tests.test_mysql import MYSQL_ENABLED, fixture_reset
from translacat_tts.contract import ClaimedJob, JobRequest, PlaybackMetrics, ProviderMetrics, now_ms
from translacat_tts.mysql_config import Retention, fingerprint_key
from translacat_tts.mysql_store import MysqlStore
from translacat_tts.providers import RunpodProvider
from translacat_tts.worker import Worker


class GroupPipelineTest(unittest.TestCase):
    """保存が一件ずつ進む間にも変換を二件以内で継続できることを確かめる。"""

    def test_one_writer_does_not_block_encoding(self):
        """保存待ちの最後の文の取消も公開前に反映し、先行文だけを保存する。"""
        jobs = tuple(
            ClaimedJob(str(i), "novel", f"原文{i}", "ja", "voice", 1000, 0, now_ms() + 90_000)
            for i in range(4)
        )
        worker = Worker(Mock(), Mock(), Mock(), 20, remote_queue=True)
        worker._active = {job.job_id: threading.Event() for job in jobs}
        raw = tone()
        worker.provider.synthesize.return_value = raw
        entered = threading.Event()
        release = threading.Event()
        all_encoded = threading.Event()
        converted = []
        lock = threading.Lock()

        def save(*args):
            """最初の保存をテスト側から解放するまで待つ。"""
            entered.set()
            release.wait(4)

        def encode(*args):
            """最後の変換が終わった時点で、保存中の文を再確認する。"""
            with lock:
                converted.append(args[3])
                if len(converted) == len(jobs):
                    all_encoded.set()
            return b"opus"

        worker.store.finish.side_effect = save
        worker._encoder.encode.side_effect = encode
        try:
            with patch("translacat_tts.worker.split_sentences", return_value=[raw] * 4):
                worker._run_group(jobs)
            self.assertTrue(entered.wait(1))
            self.assertTrue(all_encoded.wait(1))
            self.assertEqual(worker.store.finish.call_count, 1)
            saving = worker.store.finish.call_args.args[0]
            cancelled = next(job.job_id for job in jobs if job.job_id != saving)
            worker.cancel_active(cancelled)
        finally:
            release.set()
            worker._join_encoder()

        rows = {call.args[0]: call.args for call in worker.store.finish.call_args_list}
        self.assertEqual(worker.store.finish.call_count, 4)
        self.assertEqual(rows[cancelled][1:3], (None, "cancelled"))
        self.assertEqual(sum(row[1] == b"opus" for row in rows.values()), 3)
        worker.provider.synthesize.assert_called_once()
        for row in rows.values():
            self.assertGreaterEqual(row[3].split_ms, 0)
            self.assertGreaterEqual(row[3].encode_wait_ms, 0)
            self.assertGreaterEqual(row[3].store_wait_ms, 0)

    def test_engine_time_requires_known_integer(self):
        """報告のない値と無効な計測値をゼロ秒として記録しない。"""
        for value in (None, "99", -1, True, 1.25, 2**53, 0, 12940):
            with self.subTest(value=value):
                metrics = ProviderMetrics()
                RunpodProvider._record({"output": {"engine_ms": value}}, metrics)
                self.assertEqual(metrics.engine_ms, value if value in (0, 12940) else None)

    @unittest.skipUnless(MYSQL_ENABLED, "isolated MySQL fixture not configured")
    def test_bounded_cold_receipt_preserves_order_and_cache(self):
        """八文の新規受付は文数に比例する往復を避け、別名では既存音声を使う。"""
        store = MysqlStore(fixture_reset(), "runpod/group", 8, Retention(), fingerprint_key())
        self.addCleanup(store.close)
        accepted = now_ms()
        commands = [
            (f"k-{i}", JobRequest(f"次の文{i}", "ja", "voice", 1000, 0, accepted + 90_000))
            for i in range(8)
        ]

        # 取引制御も含む往復数を測る。処理時間の揺れは合否に使わない。
        with patch.object(store._db, "_execute_command", wraps=store._db._execute_command) as command:
            rows, duplicate = store.submit_playback_batch(commands, accepted)
            self.assertLessEqual(command.call_count, 13)
        self.assertFalse(duplicate)
        self.assertEqual([row["key"] for row in rows], [key for key, _ in commands])
        self.assertTrue(all(row["state"] == "queued" for row in rows))

        # 再照会で元の順番と冪等な ID を保つ。新しい課金を発生させない。
        again, duplicate = store.submit_playback_batch(commands, accepted)
        self.assertTrue(duplicate)
        ids = [row["job_id"] for row in rows]
        self.assertEqual([row["job_id"] for row in again], ids)
        group = store.claim_playback(())
        self.assertEqual([item.job_id for item in group], ids)
        for i, item in enumerate(group):
            metrics = PlaybackMetrics(split_ms=3, encode_wait_ms=5, store_wait_ms=7, engine_ms=8_000)
            store.finish(item.job_id, bytes([i]), None, metrics, 1, 1)

        # 保存待ちは順番待ちにガード取得分を加え、既存の JSON で読み取れる。
        observed = store.status("novel", ids[0])["metrics"]
        self.assertEqual(observed["split_ms"], 3)
        self.assertEqual(observed["encode_wait_ms"], 5)
        self.assertGreaterEqual(observed["store_wait_ms"], 7)
        self.assertEqual(observed["engine_ms"], 8_000)

        aliases = [("again-" + key, request) for key, request in commands]
        cached, _ = store.submit_playback_batch(aliases, now_ms())
        self.assertTrue(all(item["cache_hit"] for item in cached))
        for i, row in enumerate(cached):
            self.assertIsNone(store.audio("ll", row["job_id"]))
            self.assertEqual(store.audio("novel", row["job_id"]), bytes([i]))
        self.assertFalse(store.claim_playback(()))
