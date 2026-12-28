"""実データや外部モデルを使わず、個別合成の応答喪失と消去の競合を確認する。"""

import base64
import http.client
import json
import os
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from tests import test_contract as contract
from tests.test_mysql import MYSQL_ENABLED, fixture_reset
from translacat_tts.api.private_jobs import PRIVATE
from translacat_tts.contract import now_ms
from translacat_tts.mysql_config import MysqlConfig
from translacat_tts.runtime import configured_service
from translacat_tts.service import JOBS


@unittest.skipUnless(MYSQL_ENABLED, "requires isolated MySQL")
class PrivateJobTest(unittest.TestCase):
    """個別経路だけを有効にし、従来の HTTP と保存済みバイト列も同時に検査する。"""

    def setUp(self):
        """隔離ソケットの確認後に専用テーブルを作り、ループバックの模擬供給元を用意する。"""
        self.db = fixture_reset()
        ddl = Path(__file__).parents[1] / "translacat_tts/mysql_migrations/optional_private_deletions.sql"
        with MysqlConfig.from_environment(migration=True).connect() as db, db.cursor() as cursor:
            cursor.execute(ddl.read_text(encoding="utf-8"))
        with self.db.connect() as db, db.cursor() as cursor:
            cursor.execute("DELETE FROM tts_private_deletions")
            db.commit()

        # 実環境の資格を参照せず、外部送信を行わないテスト用サーバーだけを設定する。
        root = self.enterContext(tempfile.TemporaryDirectory(dir=os.environ["TTS_TEST_ROOT"]))
        self.mock = ThreadingHTTPServer(("127.0.0.1", 0), contract.RunpodMock)
        self.mock.release = threading.Event()
        self.mock.calls, self.mock.cancels = [], []
        self.mock.wav_b64 = base64.b64encode(contract.tone()).decode("ascii")
        port = self.enterContext(contract.serving(self.mock))
        self.enterContext(patch.dict(os.environ, {
            "TTS_LL_TOKEN": contract.TOKENS["ll"], "TTS_NOVEL_TOKEN": contract.TOKENS["novel"],
            "TTS_PROFILE_REVISION": "private-test", "TTS_WORK_DIR": root, "TTS_STORAGE": "mysql",
            "TTS_PROVIDER": "runpod", "TTS_RUNPOD_URL": f"http://127.0.0.1:{port}",
            "TTS_RUNPOD_TOKEN": "isolated-runpod-token", "TTS_VOICES": contract.VOICE,
            "TTS_PRIVATE_JOBS": "1",
        }))
        self.key = f"p1.ll.{now_ms()}.{uuid.uuid4().hex}"
        self.op = uuid.uuid4().hex
        self.body = {"text": "検証用です。", "language": "ja", "voice": contract.VOICE}

    # 本文を送らない照会・消去でも認証と操作キーを独立に設定する。
    def _call(self, method, key=None, consumer="ll", body=None, operation=None):
        headers = {"Idempotency-Key": key or self.key}
        if consumer:
            headers["Authorization"] = "Bearer " + contract.TOKENS[consumer]
        if body:
            headers["Content-Type"] = "application/json"
        path = PRIVATE
        if operation:
            path += "/content"
            headers["X-TTS-Deletion-Id"] = operation

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(method, path, json.dumps(body) if body else None, headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    # テスト用サーバーを一つだけ開き、終了時にはワーカーより先に HTTP を閉じる。
    def _start(self):
        app, worker = self.enterContext(configured_service())
        self.port = self.enterContext(contract.serving_api(app))
        return worker.store

    def test_first_playback_after_idle_readers(self):
        """無操作で両方の読取接続が切れても受付と音声取得を一度ずつ成功させる。"""
        store = self._start()
        regular = contract.request(self.port, "POST", JOBS, "ll", self.body, self.key)[2]
        private = self._call("POST", body=self.body)[1]
        for job in (regular, private):
            contract.await_condition(lambda: store.audio("ll", job["job_id"]), seconds=10)

        # このテストの二つの接続だけを短い期限にする。更新・心拍と DB 設定には触れない。
        for reader in (store._status_reader, store._audio_reader):
            with reader.cursor() as cursor:
                cursor.execute("SET SESSION wait_timeout=1")
        previous = (store._status_reader._db, store._audio_reader._db)
        time.sleep(2.1)
        command = dict(self.body, mode="playback", buffer_ms=500)

        # 同じキーと本文でも認証範囲は共有しない。再送なしで最初の応答から音声を取得する。
        with patch.object(store, "submit", wraps=store.submit) as submit:
            code, _, job = contract.request(self.port, "POST", JOBS, "novel", command, self.key)
            self.assertEqual(code, 202)
            submit.assert_called_once()
        path = f"{JOBS}/{job['job_id']}"
        contract.await_condition(
            lambda: contract.request(self.port, "GET", path, "novel")[2]["state"] == "succeeded",
            seconds=10,
        )
        status, media, data = contract.request(self.port, "GET", path + "/audio", "novel")
        self.assertEqual((status, media, data[:4]), (200, "audio/ogg; codecs=opus", b"OggS"))
        self.assertIsNot(previous[0], store._status_reader._db)
        self.assertIsNot(previous[1], store._audio_reader._db)
        self.assertFalse(store._lost.is_set())
        self.assertEqual(contract.request(self.port, "GET", path + "/audio", "ll")[0], 404)

        # 個別削除後も通常 LL と小説の音声は保持し、供給元の追加呼出しを許さない。
        self.assertTrue(self._call("DELETE", operation=self.op)[1]["complete"])
        self.assertIsNone(store.audio("ll", private["job_id"]))
        self.assertTrue(store.audio("ll", regular["job_id"]))
        self.assertEqual(store.audio("novel", job["job_id"]), data)
        self.assertEqual(len(self.mock.calls), 3)

    def test_disabled_and_retention(self):
        """明示的な有効化と十分な停止印の保持期間が必要になる。"""
        with patch.dict(os.environ, TTS_JOB_TTL_SECONDS="60", TTS_AUDIO_TTL_SECONDS="60"):
            with self.assertRaisesRegex(ValueError, "private_retention_too_short"):
                self._start()

        with patch.dict(os.environ, TTS_PRIVATE_JOBS="0"):
            self._start()
            self.assertEqual(self._call("POST", body=self.body)[0], 404)
            self.assertFalse(self.mock.calls)

    def test_preempt_unknown_and_wrong_owner(self):
        """未着要求の事前遮断と、別の操作・主体・期限切れ要求の拒否を確認する。"""
        self._start()
        self.assertEqual(self._call("GET")[0], 404)
        self.assertEqual(self._call("GET", operation=self.op)[0], 404)
        self.assertEqual(self._call("DELETE", consumer=None, operation=self.op)[0], 401)
        self.assertEqual(self._call("DELETE", consumer="novel", operation=self.op)[0], 400)
        self.assertEqual(self._call("DELETE", operation="bad")[0], 400)

        # 受付前の削除が確定すれば、その後の遅延 POST は合成しない。
        status, receipt = self._call("DELETE", operation=self.op)
        self.assertEqual((status, receipt["complete"]), (200, True))
        self.assertEqual(self._call("GET", operation=self.op), (200, receipt))
        self.assertEqual(self._call("POST", body=self.body)[0], 409)
        self.assertEqual(self._call("DELETE", operation=uuid.uuid4().hex)[0], 409)
        stale = f"p1.ll.{now_ms() - 310_000}.{uuid.uuid4().hex}"
        self.assertEqual(self._call("POST", key=stale, body=self.body)[0], 409)
        self.assertFalse(self.mock.calls)

    def test_running_and_queued(self):
        """取消後の終了まで保留し、後続待機ジョブを供給元へ送らない。"""
        self._start()
        self._call("POST", body=dict(self.body, text="cancel running"))
        contract.await_condition(lambda: len(self.mock.calls) == 1)
        other = f"p1.ll.{now_ms()}.{uuid.uuid4().hex}"
        self.assertEqual(self._call("POST", key=other, body=self.body)[0], 202)

        # 待機分は直ちに消せるが、実行分は停止確認の後でのみ完了となる。
        self.assertEqual(self._call("DELETE", key=other, operation=self.op)[0], 200)
        status, receipt = self._call("DELETE", operation=self.op)
        self.assertEqual((status, receipt["complete"]), (202, False))
        contract.await_condition(lambda: self._call("GET", operation=self.op)[0] == 200)
        self.assertEqual(len(self.mock.calls), 1)
        self.assertEqual(self.mock.cancels, ["0"])

    def test_recover_restart_isolation_and_physical_cleanup(self):
        """応答を捨てた後も元の ID を復元し、同文の別の個別音声・通常音声を保持する。"""
        with configured_service() as (app, worker), contract.serving_api(app) as self.port:
            # 通常経路と文字列が同一のキーでも、別の個別ジョブとして一度だけ生成する。
            public = dict(self.body, mode="playback", buffer_ms=500)
            regular = contract.request(self.port, "POST", JOBS, "novel", public, self.key)[2]
            regular_ll = contract.request(self.port, "POST", JOBS, "ll", self.body, self.key)[2]
            with ThreadPoolExecutor(max_workers=4) as pool:
                codes = list(pool.map(lambda _: self._call("POST", body=self.body)[0], range(4)))
            self.assertEqual(sorted(codes), [200, 200, 200, 202])
            private = self._call("GET")[1]
            other = f"p1.ll.{now_ms()}.{uuid.uuid4().hex}"
            sibling = self._call("POST", key=other, body=self.body)[1]
            novel_key = self.key.replace(".ll.", ".novel.")
            novel = self._call("POST", key=novel_key, consumer="novel", body=public)[1]
            self.assertEqual(self._call("POST", body=dict(self.body, text="変更"))[0], 409)

            # 全件が独立した音声を持つまで待つ。通常経路のキーも復元には使えない。
            jobs = [("ll", private), ("ll", sibling), ("ll", regular_ll), ("novel", regular), ("novel", novel)]
            for name, job in jobs:
                contract.await_condition(lambda: worker.store.audio(name, job["job_id"]), seconds=10)
            self.assertEqual(len(self.mock.calls), 5)
            self.assertEqual(self._call("GET", consumer="novel")[0], 400)

        # プロセスのメモリを引き継がず、保存済みの同じキーで照会・消去をやり直す。
        store = self._start()
        self.assertEqual(self._call("GET"), (200, private))
        result = self._call("DELETE", operation=self.op)
        self.assertEqual(result, (200, {
            "consumer": "ll", "job_id": private["job_id"], "operation_id": self.op,
            "version": "private-v1", "handle": self.key, "complete": True,
        }))
        self.assertEqual(self._call("DELETE", operation=self.op), result)
        self.assertEqual(self._call("GET", operation=self.op), result)
        self.assertEqual(self._call("POST", body=self.body)[0], 409)
        self.assertIsNone(store.audio("ll", private["job_id"]))
        for name, job in jobs[1:]:
            self.assertTrue(store.audio(name, job["job_id"]))
        self.assertEqual(self._call("DELETE", key=novel_key, consumer="novel", operation=self.op)[0], 200)
        self.assertTrue(store.audio("novel", regular["job_id"]))
        self.assertEqual(len(self.mock.calls), 5)

        # 取り残された断片があれば GET は成功にせず、同一 DELETE で回収する。
        with self.db.connect() as db, db.cursor() as cursor:
            cursor.execute("INSERT INTO tts_audio_segments (artifact_id,part,data) VALUES (%s,0,%s)",
                           (private["job_id"], b"synthetic"))
            db.commit()
        self.assertEqual(self._call("GET", operation=self.op)[0], 202)
        self.assertEqual(self._call("DELETE", operation=self.op), result)
