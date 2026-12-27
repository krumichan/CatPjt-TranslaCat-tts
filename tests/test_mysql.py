"""所有者を限定した MySQL 8.4 ソケットでキュー・保管期限・HTTP 互換を検証する。"""

import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from pymysql.err import OperationalError

from tests import test_contract as contract
from translacat_tts.contract import JobRequest, ProviderMetrics, RequestError, now_ms
from translacat_tts.mysql_config import MysqlConfig, Retention, fingerprint_key
from translacat_tts.mysql_store import AUDIO_PART_BYTES, MysqlStore
from translacat_tts.service import JOBS, configured_service
from translacat_tts.store import StoreUnavailable


MYSQL_ENABLED = os.getenv("TTS_TEST_MYSQL") == "1"


def fixture_reset() -> MysqlConfig:
    """JobId 所有の専用ソケットと合成 schema だけを初期化する。"""
    config = MysqlConfig.from_environment()
    base = Path(os.environ["TTS_TEST_ROOT"]).resolve(strict=True)
    socket = Path(config.socket).resolve(strict=True) if config.socket else None
    if (config.database != "translacat_tts_fixture" or socket is None or not socket.is_relative_to(base)
            or not (base / "mysql-tts-fixture.marker").is_file()):
        raise RuntimeError("expected_owned_mysql_fixture")
    with config.connect() as db, db.cursor() as cursor:
        cursor.execute("SELECT owner_id FROM tts_queue_guard WHERE id=1")
        if cursor.fetchone()["owner_id"]:
            raise RuntimeError("previous_mysql_test_still_owns_fixture")
        for table in ("tts_audio_segments", "tts_audio", "tts_jobs"):
            cursor.execute(f"DELETE FROM {table}")
        db.commit()
    return config


@unittest.skipUnless(MYSQL_ENABLED, "isolated MySQL fixture not configured")
class MysqlContractTest(contract.ContractTest):
    """SQLite と同じ HTTP 契約を MySQL で再生し、並行受付と削除を追加する。"""

    def _make_store(self):
        return MysqlStore(fixture_reset(), "runpod/fixture-v1", 500, Retention(), fingerprint_key())

    def test_concurrent_unique_and_duplicate_receipts(self):
        """実行中の一件を保持し、同時 POST の集合と一回の重複受付を確認する。"""
        self._submit("ll", "blocking", "hold")
        contract.await_condition(lambda: len(self.mock.calls) == 1)
        barrier = threading.Barrier(24)

        def submit(index):
            """全呼び出しを同時に解放し、同一キーと独自キーを混在させる。"""
            barrier.wait(timeout=5)
            key, text = ("same-opaque-key", "同じ質問") if index < 12 else (f"unique-{index}", f"質問 {index}")
            return self._submit("ll", key, text)

        with ThreadPoolExecutor(max_workers=24) as pool:
            results = list(pool.map(submit, range(24)))
        shared, unique = results[:12], results[12:]
        self.assertEqual(sorted(code for code, _, _ in shared), [200] * 11 + [202])
        self.assertEqual(len({job["job_id"] for _, _, job in shared}), 1)
        self.assertTrue(all(code == 202 for code, _, _ in unique))
        self.assertEqual(len({job["job_id"] for _, _, job in results}), 13)
        self.assertEqual(len(self.mock.calls), 1)
        self.mock.release.set()

    def test_erase_preserves_contract_and_revokes_only_its_artifact(self):
        """取消の契約を保ち、削除は他利用者の音声と新しい成果物に波及させない。"""
        body = "フィクスチャ専用の原文です。"
        original = self._terminal("ll", self._submit("ll", "opaque-1", body)[2])
        alias = self._submit("ll", "opaque-2", body)[2]
        novel = self._terminal("novel", self._submit("novel", "opaque-1", body, mode="batch")[2])
        first = f"{JOBS}/{original['job_id']}"
        second = f"{JOBS}/{alias['job_id']}"
        other = f"{JOBS}/{novel['job_id']}"
        self.assertTrue(alias["cache_hit"])
        self.assertEqual(contract.request(self.port, "DELETE", first, "ll")[2]["state"], "succeeded")
        self.assertEqual(contract.request(self.port, "GET", first + "/audio", "ll")[0], 200)
        self.assertEqual(contract.request(self.port, "DELETE", first + "/content", "novel")[0], 404)

        # 同じ成果物の別名は取り消すが、別の consumer と新規成果物を保持する。
        for _ in range(2):
            self.assertEqual(contract.request(self.port, "DELETE", first + "/content", "ll")[0], 200)
        for path in (first, second):
            self.assertEqual(contract.request(self.port, "GET", path + "/audio", "ll")[0], 409)
        self.assertEqual(contract.request(self.port, "GET", other + "/audio", "novel")[0], 200)
        self.assertEqual(self._submit("ll", "opaque-1", body)[0], 200)
        self.assertEqual(self._submit("ll", "opaque-1", "違う原文")[0], 409)
        new = self._terminal("ll", self._submit("ll", "opaque-3", body)[2])
        self.assertFalse(new["cache_hit"])
        self.assertEqual(new["state"], "succeeded")
        self.assertEqual(contract.request(self.port, "GET", first + "/audio", "ll")[0], 409)

    def test_erase_waiting_and_running_content(self):
        """待機原文を消し、実行中の削除が供給元停止と公開抑止に結び付くことを確認する。"""
        # 先に実行レーンを使って待機中の削除を再現する。待機した原文は新しい合成を開始しない。
        running = self._submit("ll", "active", "cancel running")[2]
        contract.await_condition(lambda: len(self.mock.calls) == 1)
        waiting = self._submit("ll", "will-erase", "待っている合成用テキスト")[2]
        reply = contract.request(self.port, "DELETE", f"{JOBS}/{waiting['job_id']}/content", "ll")[2]
        self.assertEqual(reply["state"], "cancelled")

        # 実行中の原文は、保存された状態だけでなく供給元まで中断が届いたことを確認する。
        contract.request(self.port, "DELETE", f"{JOBS}/{running['job_id']}/content", "ll")
        self.assertEqual(self._terminal("ll", running)["state"], "cancelled")
        self.assertEqual(self.mock.cancels, ["0"])
        self.assertEqual(len(self.mock.calls), 1)

    def test_playback_overlaps_only_encoding_and_another_synthesis(self):
        """模擬 Runpod と実際の API・FFmpeg を通し、変換中の一件にだけ受付目安を出す。"""
        self.worker.close()
        self.store.close()
        env = {
            "TTS_LL_TOKEN": contract.TOKENS["ll"], "TTS_NOVEL_TOKEN": contract.TOKENS["novel"],
            "TTS_PROFILE_REVISION": "pipeline", "TTS_WORK_DIR": str(self.root), "TTS_STORAGE": "mysql",
            "TTS_PROVIDER": "runpod", "TTS_RUNPOD_URL": f"http://127.0.0.1:{self.mock.server_port}",
            "TTS_RUNPOD_TOKEN": "isolated-runpod-token", "TTS_VOICES": contract.VOICE,
        }
        first_encode = threading.Event()
        release = threading.Event()
        with patch.dict(os.environ, env), configured_service() as (app, worker), contract.serving_api(app) as port:
            original = worker._encoder.encode

            # 通信速度に依存せず合成と変換が重なる瞬間を観測する。
            def hold(raw, audio_format, speed, window):
                first_encode.set()
                while not release.wait(0.01):
                    window.remaining()
                return original(raw, audio_format, speed, window)

            # 異なる優先度の後続も一件だけ受け付ける。
            def offer(key, text, buffer):
                body = {
                    "text": text, "voice": contract.VOICE, "language": "ja",
                    "mode": "playback", "buffer_ms": buffer,
                }
                code, _, job = contract.request(port, "POST", JOBS, "novel", body, key)
                self.assertEqual(code, 202)
                return f"{JOBS}/{job['job_id']}"

            # 一件目の PCM 到着前は後続を開始せず、変換中も音声本体を公開しない。
            with patch.object(worker._encoder, "encode", side_effect=hold):
                first = offer("encoding", "先行する文。", 0)
                self.assertTrue(first_encode.wait(5))
                info = contract.request(port, "GET", first, "novel")[2]
                self.assertEqual((info["state"], info["provider_ready"]), ("running", True))
                self.assertEqual(contract.request(port, "GET", first + "/audio", "novel")[0], 409)
                self.assertEqual(contract.request(port, "GET", first, "ll")[0], 404)

                second = offer("following", "hold", 15_000)
                contract.await_condition(lambda: len(self.mock.calls) == 2)
                self.assertNotIn("provider_ready", contract.request(port, "GET", second, "novel")[2])
                self.assertEqual(contract.request(port, "GET", first, "novel")[2]["state"], "running")
                release.set()
                self.mock.release.set()

                # 両方の成果物を単一の変換器で順に処理し、形式と発行回数を照合する。
                for path in (first, second):
                    contract.await_condition(
                        lambda: contract.request(port, "GET", path, "novel")[2]["state"] in contract.TERMINAL
                    )
                    status = contract.request(port, "GET", path, "novel")[2]
                    self.assertEqual(status["state"], "succeeded")
                    self.assertNotIn("provider_ready", status)
                    self.assertTrue(contract.request(port, "GET", path + "/audio", "novel")[2].startswith(b"OggS"))
                self.assertEqual(len(self.mock.calls), 2)

    def test_mysql_environment_entrypoint(self):
        """runtime 資格情報と loopback Runpod だけで MySQL 構成のアプリを起動できる。"""
        # 共通の app 組み立てから所有権・sweep のライフサイクルを実際に起動する。
        self.worker.close()
        self.store.close()
        env = {
            "TTS_LL_TOKEN": contract.TOKENS["ll"], "TTS_NOVEL_TOKEN": contract.TOKENS["novel"],
            "TTS_PROFILE_REVISION": "configured-fixture", "TTS_WORK_DIR": str(self.root), "TTS_STORAGE": "mysql",
            "TTS_PROVIDER": "runpod", "TTS_RUNPOD_URL": f"http://127.0.0.1:{self.mock.server_port}",
            "TTS_RUNPOD_TOKEN": "isolated-runpod-token", "TTS_VOICES": contract.VOICE,
        }
        with patch.dict(os.environ, env), configured_service() as (app, _), contract.serving_api(app) as port:
            self.assertEqual(contract.request(port, "GET", "/healthz", None)[0], 200)
            body = {"text": "試験用の音声です", "voice": contract.VOICE, "language": "ja"}
            code, _, job = contract.request(port, "POST", JOBS, "ll", body, "opaque-configured")
            self.assertEqual(code, 202)
            path = f"{JOBS}/{job['job_id']}"

            def completed():
                """公開された WAV がダウンロード可能になったか確認する。"""
                return contract.request(port, "GET", path + "/audio", "ll")[0] == 200

            contract.await_condition(completed)
            self.assertEqual(contract.request(port, "DELETE", path + "/content", "ll")[0], 200)
            self.assertEqual(contract.request(port, "GET", path + "/audio", "ll")[0], 409)


@unittest.skipUnless(MYSQL_ENABLED, "isolated MySQL fixture not configured")
class MysqlStorageTest(unittest.TestCase):
    """DB の実データとリースの期限を検証する。"""

    def setUp(self):
        """自分のテストスキーマを空にする。"""
        self.config = fixture_reset()
        self.key = fingerprint_key()

    def _store(self, retention=Retention(), key=None) -> MysqlStore:
        """テストだけで指定する TTL と鍵で独立した接続を開く。"""
        return MysqlStore(self.config, "fixture", 500, retention, self.key if key is None else key)

    def _submit(self, store, key, text, *, accepted=None):
        """小説の一段落をテスト用に受け付ける。"""
        timestamp = now_ms() if accepted is None else accepted
        body = {"text": text, "language": "ja", "voice": contract.VOICE, "mode": "batch"}
        request = JobRequest.parse(body, "novel", timestamp, {contract.VOICE})
        return store.submit("novel", key, request, timestamp)

    def test_overlap_rejects_aliases_and_protects_priority(self):
        """同じ内容、別言語、バッチと LL が次の合成として割り込めないことを確認する。"""
        store = self._store()
        self.addCleanup(store.close)

        # 保持している区間と同じ音声を別キーで要求する。
        def offer(key, text, *, consumer="novel", language="ja", priority=0):
            accepted = now_ms()
            command = JobRequest(text, language, contract.VOICE, 1000, priority, accepted + 30_000)
            return store.submit(consumer, key, command, accepted)[0]

        first = offer("original", "一行目")
        self.assertEqual(store.claim().job_id, first)
        alias = offer("alias", "一行目")
        self.assertIsNone(store.claim_during_encoding(first))
        store.finish(first, b"existing", None, ProviderMetrics(), 1, 1)
        self.assertIsNone(store.claim())
        self.assertTrue(store.status("novel", alias)["cache_hit"])
        self.assertEqual(store.audio("novel", alias), b"existing")

        # 先頭が異なる用途なら順序を飛ばさず、取り消した後にだけ次候補へ進む。
        active = offer("active", "二行目")
        self.assertEqual(store.claim().job_id, active)
        for consumer, language, priority in (("ll", "ja", 0), ("novel", "ko", 0), ("novel", "ja", 2)):
            queued = offer(consumer + language, "別用途", consumer=consumer, language=language, priority=priority)
            self.assertIsNone(store.claim_during_encoding(active))
            self.assertTrue(store.cancel(consumer, queued))

        # 古い ID、通常の claim、三件目の同時処理をいずれも拒否する。
        following = offer("following", "三行目")
        self.assertIsNone(store.claim_during_encoding(first))
        self.assertIsNone(store.claim())
        self.assertEqual(store.claim_during_encoding(active).job_id, following)
        last = offer("last", "四行目")
        self.assertIsNone(store.claim_during_encoding(active))
        self.assertIsNone(store.claim_during_encoding(following))
        store.finish(following, b"next", None, ProviderMetrics(), 1, 1)
        store.cancel("novel", active)
        self.assertIsNone(store.claim_during_encoding(active))
        self.assertEqual(store.status("novel", last)["state"], "queued")

    def test_reads_and_claim_do_not_share_the_guard(self):
        """更新ガード保持中にも状態と音声を取得でき、読取中にも一件だけ先占できる。"""
        store = self._store()
        self.addCleanup(store.close)
        ready, _ = self._submit(store, "prepared", "準備済み。")
        self.assertEqual(store.claim().job_id, ready)
        store.finish(ready, b"complete", None, ProviderMetrics(), 1, 1)
        queued, _ = self._submit(store, "next", "待機中。")
        self._submit(store, "third", "三番目。")

        # 更新ロックを解放する前に両方の参照が完了しなければ、以前の直列化に戻っている。
        with ThreadPoolExecutor(max_workers=2) as pool:
            with store._transaction():
                started = time.monotonic()
                state = pool.submit(store.status, "novel", queued)
                audio = pool.submit(store.audio, "novel", ready)
                self.assertEqual(state.result(timeout=5)["state"], "queued")
                self.assertEqual(audio.result(timeout=5), b"complete")
                print("tts_reads_during_guard_ms", round((time.monotonic() - started) * 1000))

            # 参照専用接続を使用中でも書込みは進むが、二つ目の実行権は渡さない。
            with store._audio_reader.cursor(), store._status_reader.cursor():
                started = time.monotonic()
                self.assertEqual(pool.submit(store.claim).result(timeout=5).job_id, queued)
                print("tts_claim_during_reads_ms", round((time.monotonic() - started) * 1000))
                self.assertIsNone(pool.submit(store.claim).result(timeout=5))

    def test_revocation_between_audio_reads(self):
        """断片取得と最終照会の間の別名削除を検出し、最初に読んだ音声を返さない。"""
        store = self._store()
        self.addCleanup(store.close)
        job, _ = self._submit(store, "source", "共通音声")
        self.assertEqual(store.claim().job_id, job)
        store.finish(job, b"a" * (AUDIO_PART_BYTES + 1), None, ProviderMetrics(), 1, 1)
        alias, _ = self._submit(store, "alias", "共通音声")
        original = store._snapshot
        entered = threading.Event()
        resume = threading.Event()
        reads = 0

        # 実際の DB 照会は置換せず、二回目の直前だけ同期する。
        def snapshot(*args):
            nonlocal reads
            reads += 1
            if reads == 2:
                entered.set()
                self.assertTrue(resume.wait(timeout=6))
            return original(*args)

        with patch.object(store, "_snapshot", side_effect=snapshot), ThreadPoolExecutor(max_workers=2) as pool:
            audio = pool.submit(store.audio, "novel", alias)
            try:
                self.assertTrue(entered.wait(timeout=5))
                self.assertTrue(pool.submit(store.erase_content, "novel", job).result(timeout=5))
            finally:
                resume.set()
            self.assertIsNone(audio.result(timeout=5))
        self.assertIsNone(store.audio("novel", job))

    def test_read_fencing_without_writing(self):
        """読み取りだけの旧所有者にもリース失効を適用し、更新権を復活させない。"""
        store = self._store()
        self.addCleanup(store.close)
        job, _ = self._submit(store, "lease", "音声")
        self.assertEqual(store.status("novel", job)["state"], "queued")
        with self.config.connect() as db, db.cursor() as cursor:
            cursor.execute("UPDATE tts_queue_guard SET lease_ms=0 WHERE id=1")
            db.commit()

        # 所有者を交代させ、検証後のフィクスチャに期限切れの ID を残さない。
        with self.assertRaises(StoreUnavailable):
            store.status("novel", job)
        with self.assertRaises(StoreUnavailable):
            store.audio("novel", job)
        replacement = self._store()
        self.addCleanup(replacement.close)
        self.assertEqual(replacement.claim().job_id, job)

    def test_recovery_and_fencing(self):
        """期限切れ所有者を置換し、中断済みの合成は再実行しない。"""
        initial = self._store()
        self.addCleanup(initial.close)
        running, _ = self._submit(initial, "running-opaque", "実行開始済み")
        queued, _ = self._submit(initial, "queued-opaque", "まだ待機中")
        self.assertEqual(initial.claim().job_id, running)
        with self.assertRaisesRegex(ValueError, "tts_store_already_owned"):
            self._store()
        with self.config.connect() as db, db.cursor() as cursor:
            cursor.execute("UPDATE tts_queue_guard SET lease_ms=0 WHERE id=1")
            db.commit()
        second = self._store()
        self.addCleanup(second.close)
        with self.assertRaises(StoreUnavailable):
            initial.finish(running, b"late", None, ProviderMetrics(), 1, 1)
        self.assertEqual(second.status("novel", running)["error"], "worker_interrupted")
        self.assertEqual(self._submit(second, "running-opaque", "実行開始済み"), (running, True))
        self.assertEqual(second.claim().job_id, queued)
        second.close()
        with self.assertRaisesRegex(ValueError, "tts_fingerprint_key_mismatch"):
            self._store(key=b"X" * 32)

    def test_runtime_cannot_apply_schema_changes(self):
        """実行アカウントの DDL 拒否を同じ専用 DB 内で確認する。"""
        with self.config.connect() as db, db.cursor() as cursor:
            with self.assertRaises(OperationalError) as denied:
                cursor.execute("CREATE TABLE unexpected_runtime_fixture (id INT PRIMARY KEY)")
            self.assertEqual(denied.exception.args[0], 1142)

    def test_retention_keeps_job_records_until_audio_is_physically_removed(self):
        """期限切れ結果が一回の回収上限を超えても所有者と別名を次回へ残す。"""
        # 期限が異なる九件と最後の結果を共有する別名を合成入力から作る。
        store = self._store()
        self.addCleanup(store.close)
        jobs = []
        for index in range(9):
            job, _ = self._submit(store, f"backlog-{index}", f"回収候補 {index}")
            self.assertEqual(store.claim().job_id, job)
            store.finish(job, b"fixture-audio", None, ProviderMetrics(), 1, 1)
            jobs.append(job)
        tail = jobs[-1]
        alias, _ = self._submit(store, "backlog-alias", "回収候補 8")
        with self.config.connect() as db, db.cursor() as cursor:
            cursor.execute("UPDATE tts_audio SET expires_ms=1")
            cursor.execute("UPDATE tts_audio SET expires_ms=2 WHERE artifact_id=%s", (tail,))
            cursor.execute("UPDATE tts_jobs SET purge_ms=3")
            db.commit()

        # 一回目は音声八件と対応するジョブだけを消し、残りは期限切れでも物理行を維持する。
        self.assertEqual(store.purge_expired(), (8, 8))
        self.assertIsNone(store.status("novel", tail))
        self.assertIsNone(store.audio("novel", alias))
        with self.config.connect() as db, db.cursor() as cursor:
            cursor.execute("SELECT job_id FROM tts_jobs ORDER BY job_id")
            self.assertEqual({row["job_id"] for row in cursor.fetchall()}, {tail, alias})
            cursor.execute("SELECT COUNT(*) AS n FROM tts_audio_segments WHERE artifact_id=%s", (tail,))
            self.assertEqual(cursor.fetchone()["n"], 1)

        # 次の周期で音声を最後まで消してから対応する全ジョブ行を消す。再試行は冪等になる。
        self.assertEqual(store.purge_expired(), (1, 2))
        self.assertEqual(store.purge_expired(), (0, 0))
        with self.config.connect() as db, db.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) AS n FROM tts_audio_segments")
            self.assertEqual(cursor.fetchone()["n"], 0)

    def test_reused_expired_request_key_removes_previous_audio(self):
        """回収周期を待たずに冪等キーを再利用しても失効した断片を残さない。"""
        # 期限切れの旧ジョブと音声を実 DB に用意する。
        store = self._store()
        self.addCleanup(store.close)
        old, _ = self._submit(store, "reusable-key", "以前の合成")
        self.assertEqual(store.claim().job_id, old)
        store.finish(old, b"fixture-audio", None, ProviderMetrics(), 1, 1)
        with self.config.connect() as db, db.cursor() as cursor:
            cursor.execute("UPDATE tts_audio SET expires_ms=2 WHERE artifact_id=%s", (old,))
            cursor.execute("UPDATE tts_jobs SET purge_ms=3 WHERE job_id=%s", (old,))
            db.commit()

        # 新しい受付は旧 ID を引き継がず、旧音声の親と断片を残さない。
        new, duplicate = self._submit(store, "reusable-key", "新しい合成")

        self.assertFalse(duplicate)
        self.assertNotEqual(new, old)
        with self.config.connect() as db, db.cursor() as cursor:
            for table in ("tts_audio", "tts_audio_segments"):
                cursor.execute(f"SELECT COUNT(*) AS n FROM {table} WHERE artifact_id=%s", (old,))
                self.assertEqual(cursor.fetchone()["n"], 0)

    def test_declared_retention_chunks_and_key_reuse(self):
        """期限を実時計で進めて論理失効、分割削除、冪等 TTL 後の再受付を確認する。"""
        store = self._store(Retention(input_seconds=1, audio_seconds=1, job_seconds=3, sweep_seconds=1))
        self.addCleanup(store.close)
        job, _ = self._submit(store, "processed-opaque", "保持試験 🧪")
        self.assertEqual(store.claim().job_id, job)
        audio = bytes(range(256)) * (AUDIO_PART_BYTES // 128 + 1)
        store.finish(job, audio, None, ProviderMetrics(), 1, 1)
        self.assertEqual(store.audio("novel", job), audio)
        with self.config.connect() as db, db.cursor() as cursor:
            cursor.execute("SELECT synthesis_text, request_key FROM tts_jobs WHERE job_id=%s", (job,))
            record = cursor.fetchone()
            self.assertIsNone(record["synthesis_text"])
            self.assertEqual(len(record["request_key"]), 32)
            self.assertNotEqual(record["request_key"], b"processed-opaque")
            cursor.execute("SELECT COUNT(*) AS n FROM tts_audio_segments WHERE artifact_id=%s", (job,))
            self.assertEqual(cursor.fetchone()["n"], 3)

        # 入力 TTL は長い batch の期限より優先し、音声 TTL 後もメタデータを残す。
        accepted = now_ms()
        expires, _ = self._submit(store, "too-old", "受付から期限が過ぎる", accepted=accepted)
        self.assertEqual(store.status("novel", expires)["deadline_ms"], accepted + 1000)
        contract.await_condition(lambda: store.audio("novel", job) is None, seconds=4)
        self.assertEqual(store.status("novel", job)["state"], "succeeded")
        self.assertEqual(store.purge_expired()[0], 1)
        contract.await_condition(lambda: store.status("novel", expires)["state"] == "expired", seconds=4)
        with self.assertRaisesRegex(RequestError, "idempotency_conflict"):
            self._submit(store, "processed-opaque", "違う内容")

        # 古いジョブの API 可視性と DB の物理行を確認してから同じキーを再使用する。
        contract.await_condition(lambda: store.status("novel", job) is None, seconds=5)
        self.assertGreaterEqual(store.purge_expired()[1], 1)
        with self.config.connect() as db, db.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) AS n FROM tts_audio_segments WHERE artifact_id=%s", (job,))
            self.assertEqual(cursor.fetchone()["n"], 0)
            cursor.execute("SELECT COUNT(*) AS n FROM tts_jobs WHERE job_id=%s", (job,))
            self.assertEqual(cursor.fetchone()["n"], 0)
        new, duplicate = self._submit(store, "processed-opaque", "新しい内容")
        self.assertFalse(duplicate)
        self.assertNotEqual(new, job)


if __name__ == "__main__":
    unittest.main()
