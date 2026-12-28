"""MySQL が未設置でも検証できる、読み取り失効と接続分離の境界。"""

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, Mock

from pymysql.err import OperationalError

from translacat_tts.migrate import SCHEMA_VERSION
from translacat_tts.mysql_store import MysqlStore, _ReadConnection
from translacat_tts.store import StoreUnavailable


class ReadIsolationTest(unittest.TestCase):
    """読み取りの途中で権限・期限・公開状態が変わる場合を模擬する。"""

    def setUp(self):
        """接続とデータだけを模擬し、実装の照合順序を使用する。"""
        self.store = MysqlStore.__new__(MysqlStore)
        self.store._id = "owner"
        self.store._stop = threading.Event()
        self.store._lost = threading.Event()
        self.store._audio_reader = MagicMock()
        self.cursor = self.store._audio_reader.cursor.return_value.__enter__.return_value
        self.cursor.fetchall.return_value = [{"part": 0, "data": b"first"}, {"part": 1, "data": b"last"}]
        self.row = dict(owner_id="owner", schema_version=SCHEMA_VERSION, lease_ms=200, ms=100,
                        state="succeeded", purge_ms=160, expires_ms=140, artifact_id="a",
                        cancel_requested=0, byte_count=9)

    def test_independent_read_and_claim_locks(self):
        """実際のプロセス内ロックを保持したまま別用途の操作を完了する。SQL の待機は対象外。"""
        config = Mock()
        status_db, audio_db = MagicMock(), MagicMock()
        config.connect.side_effect = [status_db, audio_db]
        self.store._status_reader = _ReadConnection(config)
        self.store._audio_reader = _ReadConnection(config)
        self.addCleanup(self.store._status_reader.close)
        self.addCleanup(self.store._audio_reader.close)
        status = status_db.cursor.return_value.__enter__.return_value
        status.fetchone.return_value = dict(
            self.row, created_ms=10, started_ms=20, finished_ms=30, provider_metrics=None,
            cache_hit=0, profile="fixture", deadline_ms=130, error=None, adapter_ms=5, encode_ms=5,
        )
        audio = audio_db.cursor.return_value.__enter__.return_value
        audio.fetchone.return_value = self.row
        audio.fetchall.return_value = [{"part": 0, "data": b"firstlast"}]

        # 書込側だけを占有し、状態・音声の両方が同じガードを要求しないことを確認する。
        self.store._lock = threading.Lock()
        self.store._db = MagicMock()
        writer = self.store._db.cursor.return_value.__enter__.return_value
        self.store.retention = Mock(job_seconds=60)
        writer.fetchone.side_effect = [self.row, {"ms": 100}]
        writer.fetchall.side_effect = [
            [], [dict(job_id="pending", consumer="ll", text="例文", language="ja", voice="fixture",
                      speed_milli=1000, priority=0, deadline_ms=130, cache_key=b"key", provider_metrics=None)],
        ]
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.store._lock:
                started = time.monotonic()
                state = pool.submit(self.store.status, "ll", "job").result(timeout=2)
                self.assertEqual(state["state"], "succeeded")
                self.assertEqual(pool.submit(self.store.audio, "ll", "job").result(timeout=2), b"firstlast")
                print("mock_db_reads_during_writer_ms", round((time.monotonic() - started) * 1000, 2))
                self.store._db.begin.assert_not_called()

            # 両読取側を同時に占有しても一件の実行権を更新接続で確定できる。
            with self.store._status_reader.cursor(), self.store._audio_reader.cursor():
                started = time.monotonic()
                self.assertEqual(pool.submit(self.store.claim).result(timeout=2).job_id, "pending")
                print("mock_db_claim_during_reads_ms", round((time.monotonic() - started) * 1000, 2))
                self.store._db.commit.assert_called_once()
        self.assertEqual(config.connect.call_count, 2)

    def test_latest_grant_required(self):
        """削除・失効・取消・差替えの直前に読み取った断片を返さない。"""
        for change in ({"state": None}, {"purge_ms": 100}, {"expires_ms": 100},
                       {"cancel_requested": 1}, {"artifact_id": "b"}, {"byte_count": 10},
                       {"expires_ms": None}):
            with self.subTest(change=change):
                self.cursor.fetchone.side_effect = [self.row, dict(self.row, **change)]
                self.assertIsNone(self.store.audio("ll", "job"))

        # 成功時も利用者・ジョブを両方の照会に渡し、書込みガードを要求しない。
        self.cursor.fetchone.side_effect = [self.row, self.row]
        self.assertEqual(self.store.audio("ll", "job"), b"firstlast")
        for call in self.cursor.execute.call_args_list[-3::2]:
            self.assertEqual(call.args[1], ("job", "ll"))
            self.assertNotIn("FOR UPDATE", call.args[0])

    def test_owner_loss_and_incomplete_segments(self):
        """総長が同じ欠番や、回収直前の所有者交代でも失敗側に倒す。"""
        self.cursor.fetchone.side_effect = [self.row]
        self.cursor.fetchall.return_value[1]["part"] = 2
        self.assertIsNone(self.store.audio("ll", "job"))

        self.cursor.fetchall.return_value[1]["part"] = 1
        self.cursor.fetchone.side_effect = [self.row, dict(self.row, owner_id="next")]
        with self.assertRaises(StoreUnavailable):
            self.store.audio("ll", "job")
        self.assertTrue(self.store._lost.is_set())

    def test_reconnect_only_a_reused_disconnected_reader(self):
        """接続消失だけを一度再照会し、権限・構文・容量・停止・所有権の喪失を隠さない。"""
        for code, recover in ((2006, True), (2013, True), (4031, True), (1142, False),
                              (1064, False), (1040, False), (1205, False)):
            with self.subTest(code=code):
                config = Mock()
                first, second = MagicMock(), MagicMock()
                config.connect.side_effect = [first, second]
                self.store._status_reader = reader = _ReadConnection(config)
                self.addCleanup(reader.close)
                with reader.cursor():
                    pass
                first.cursor.return_value.__enter__.return_value.execute.side_effect = OperationalError(code, "fixture")
                second.cursor.return_value.__enter__.return_value.fetchone.return_value = dict(self.row, state=None)

                # 切断時も書込み接続で代用しない。新しい接続では必ず同じ利用者で照会する。
                if recover:
                    self.assertIsNone(self.store.status("novel", "job"))
                    query = second.cursor.return_value.__enter__.return_value.execute
                    self.assertEqual(query.call_args.args[1], ("job", "novel"))
                else:
                    with self.assertRaises(StoreUnavailable):
                        self.store.status("novel", "job")
                self.assertEqual(config.connect.call_count, 2 if recover else 1)
                self.assertFalse(self.store._lost.is_set())

    def test_no_replay_on_new_or_second_connection_failure(self):
        """新規接続の切断と再接続の失敗はその場で終了する。"""
        for reused in (False, True):
            config = Mock()
            first, second = MagicMock(), MagicMock()
            config.connect.side_effect = [first, second]
            self.store._status_reader = reader = _ReadConnection(config)
            self.addCleanup(reader.close)
            if reused:
                with reader.cursor():
                    pass
            for db in (first, second):
                db.cursor.return_value.__enter__.return_value.execute.side_effect = OperationalError(2013, "fixture")
            with self.assertRaises(StoreUnavailable):
                self.store.status("novel", "job")
            self.assertEqual(config.connect.call_count, 2 if reused else 1)

    def test_restart_audio_from_first_grant_after_disconnect(self):
        """旧音声の最終確認で切断した後は削除・期限切れ・所有者交代を再検査する。"""
        for change in ({"state": None}, {"expires_ms": 100}, {"purge_ms": 100},
                       {"cancel_requested": 1}, {"owner_id": "next"}, {"lease_ms": 100}):
            with self.subTest(change=change):
                self.store._lost.clear()
                config = Mock()
                first, second = MagicMock(), MagicMock()
                config.connect.side_effect = [first, second]
                self.store._audio_reader = reader = _ReadConnection(config)
                self.addCleanup(reader.close)
                with reader.cursor():
                    pass
                old = first.cursor.return_value.__enter__.return_value
                old.fetchone.side_effect = [self.row, OperationalError(2013, "fixture")]
                old.fetchall.return_value = [{"part": 0, "data": b"firstlast"}]
                new = second.cursor.return_value.__enter__.return_value
                new.fetchone.return_value = dict(self.row, **change)

                # 失効した断片は一切渡さず、リース喪失だけはサービス停止へ引き継ぐ。
                if "owner_id" in change or "lease_ms" in change:
                    with self.assertRaises(StoreUnavailable):
                        self.store.audio("ll", "job")
                    self.assertTrue(self.store._lost.is_set())
                else:
                    self.assertIsNone(self.store.audio("ll", "job"))
                self.assertEqual(config.connect.call_count, 2)
                self.assertEqual(new.execute.call_args.args[1], ("job", "ll"))
                new.fetchall.assert_not_called()

    def test_stop_or_loss_during_disconnect_prevents_reopening(self):
        """切断中の終了通知とリース喪失を再接続で取り消さない。"""
        for signal in (self.store._stop, self.store._lost):
            config = Mock()
            db = MagicMock()
            config.connect.return_value = db
            self.store._status_reader = reader = _ReadConnection(config)
            self.addCleanup(reader.close)
            with reader.cursor():
                pass
            db.close.side_effect = signal.set
            db.cursor.return_value.__enter__.return_value.execute.side_effect = OperationalError(2006, "fixture")
            with self.assertRaises(StoreUnavailable):
                self.store.status("ll", "job")
            signal.clear()
            config.connect.assert_called_once_with(autocommit=True)

    def test_read_disconnect_releases_only_this_connection(self):
        """読取失敗の同一要求内で再試行せず、次の読取だけに新しい接続を使う。"""
        config = Mock()
        first, second = MagicMock(), MagicMock()
        config.connect.side_effect = [first, second]
        reader = _ReadConnection(config)
        with self.assertRaises(StoreUnavailable):
            with reader.cursor():
                raise OperationalError(2013, "fixture")
        first.close.assert_called_once()
        config.connect.assert_called_once_with(autocommit=True)

        # 終了後の遅延接続は拒否し、更新側のリースを延長しない。
        with reader.cursor():
            self.assertEqual(config.connect.call_count, 2)
        reader.close()
        second.close.assert_called_once()
        with self.assertRaises(StoreUnavailable):
            with reader.cursor():
                self.fail("closed connection was reused")
