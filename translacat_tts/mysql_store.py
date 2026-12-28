"""MySQL と TiDB の共通 SQL で単一所有者のキューと保管期限を管理する。"""

import hashlib
import hmac
import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict

import pymysql

from .contract import (
    FORMATS, MAX_AUDIO_BYTES, MAX_PLAYBACK_ITEMS, ClaimedJob, JobRequest, PlaybackMetrics,
    ProviderMetrics, RequestError, elapsed_ms,
)
from .migrate import SCHEMA_VERSION
from .mysql_config import MysqlConfig, Retention
from .ports import StoreUnavailable
from .store import job_status_view


LEASE_MS = 30_000
HEARTBEAT_SECONDS = 4
AUDIO_PART_BYTES = 256 * 1024
DB_CLOCK = "SELECT CAST(UNIX_TIMESTAMP(CURRENT_TIMESTAMP(3)) * 1000 AS UNSIGNED) AS ms"


class _ReadDisconnected(StoreUnavailable):
    """再利用した読取接続だけが切断された。書込や新規接続の異常は含めない。"""


class _ReadConnection:
    """一用途一接続を遅延生成し、更新・心拍の接続とロックを共有しない。"""

    def __init__(self, config: MysqlConfig):
        self._config = config
        self._lock = threading.Lock()
        self._db = None
        self._closed = False

    @contextmanager
    def cursor(self):
        """一文ごとに最新の確定結果を読む。接続を破棄してから読取側にだけ切断を伝える。"""
        with self._lock:
            if self._closed:
                raise StoreUnavailable("tts_store_unavailable")
            reused = self._db is not None
            try:
                # 同じトランザクションで過去の版を読み続けない。接続ごとに UTC を設定する。
                if self._db is None:
                    self._db = self._config.connect(autocommit=True)
                    with self._db.cursor() as setup:
                        setup.execute("SET SESSION time_zone = '+00:00'")
                with self._db.cursor() as cursor:
                    yield cursor
            except pymysql.MySQLError as error:
                # 接続消失とサーバーの無操作切断だけを区別する。権限・SQL・容量の異常は再試行しない。
                self._disconnect()
                if (reused and isinstance(error, pymysql.err.OperationalError)
                        and error.args and error.args[0] in (2006, 2013, 4031)):
                    raise _ReadDisconnected("tts_store_unavailable") from None
                raise StoreUnavailable("tts_store_unavailable") from None

    # 再利用前に壊れた接続への参照を捨てる。
    def _disconnect(self) -> None:
        db, self._db = self._db, None
        if db is not None and db.open:
            db.close()

    def close(self) -> None:
        """進行中の読み取りを待ってから新規利用を止める。"""
        with self._lock:
            self._closed = True
            self._disconnect()


class MysqlStore:
    """専用スキーマのリースで一つのワーカーをフェンスし、各 API 更新を直列化する。"""

    # 所有権の取得と回復まで成功した場合だけストアを返す。接続例外は StoreUnavailable に換える。
    def __init__(self, config: MysqlConfig, profile: str, max_pending: int, retention: Retention, key: bytes,
                 *, private_jobs: bool = False):
        """マイグレーション済み DB を開き、中断中のジョブを新所有者として回復する。"""
        self.profile = profile
        self.max_pending = max_pending
        self.retention = retention
        self._key = key
        self._private_jobs = private_jobs
        self._id = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._status_reader = _ReadConnection(config)
        self._audio_reader = _ReadConnection(config)
        self._lost = threading.Event()
        self._stop = threading.Event()
        self._heartbeat = None

        # 接続後の回復に失敗したら、所有権を持たない接続を残さず例外を伝える。
        try:
            self._db = config.connect()
            try:
                self._configure_session()
                self._recover()
            except BaseException:
                self._db.close()
                raise
        except pymysql.MySQLError:
            raise StoreUnavailable("tts_store_unavailable") from None

    # TiDB のロック読み取りでは悲観モードを明示し、時刻を UTC として扱う。
    def _configure_session(self) -> None:
        with self._db.cursor() as cursor:
            cursor.execute("SELECT VERSION() AS version")
            if "tidb" in cursor.fetchone()["version"].lower():
                cursor.execute("SET SESSION tidb_txn_mode = 'pessimistic'")
            cursor.execute("SET SESSION time_zone = '+00:00'")
            cursor.execute("SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED")

    # ガードを最初にロックし、DB 時刻と所有者を確認してからキュー・音声を更新する。
    @contextmanager
    def _transaction(self, *, takeover: bool = False):
        with self._lock:
            if self._lost.is_set():
                raise StoreUnavailable("tts_store_unavailable")
            try:
                self._db.begin()
                with self._db.cursor() as cursor:
                    cursor.execute("SELECT * FROM tts_queue_guard WHERE id = 1 FOR UPDATE")
                    guard = cursor.fetchone()
                    if not guard or guard["schema_version"] != SCHEMA_VERSION:
                        raise ValueError("unsupported_tts_mysql_schema")
                    # 所有権の判断には行ロック取得後の DB 時刻を使う。待機前の時刻で失効リースを延長しない。
                    cursor.execute(DB_CLOCK)
                    timestamp = cursor.fetchone()["ms"]
                    if not takeover:
                        if guard["owner_id"] != self._id or guard["lease_ms"] <= timestamp:
                            raise StoreUnavailable("tts_lease_lost")
                        if guard["lease_ms"] - timestamp <= LEASE_MS // 2:
                            cursor.execute("UPDATE tts_queue_guard SET lease_ms = %s WHERE id = 1",
                                           (timestamp + LEASE_MS,))
                    yield cursor, guard, timestamp
                self._db.commit()
            except (pymysql.MySQLError, StoreUnavailable):
                # 曖昧なコミットを再実行せず、次の所有者と冪等キーに復旧を任せる。
                self._lost.set()
                try:
                    self._db.rollback()
                except pymysql.MySQLError:
                    pass
                raise StoreUnavailable("tts_store_unavailable") from None
            except BaseException:
                self._db.rollback()
                raise

    # 前所有者が有効なら拒否し、失効後は試行を再送せずに終端にする。
    def _recover(self) -> None:
        with self._transaction(takeover=True) as (cursor, guard, timestamp):
            # 有効時は受付窓と時計の許容差を超える保存期間と、専用テーブルを起動前に確認する。
            if self._private_jobs:
                if self.retention.job_seconds < 330:
                    raise ValueError("private_retention_too_short")
                cursor.execute("SELECT job_id,operation_key,purge_ms FROM tts_private_deletions LIMIT 0")

            key_id = hashlib.sha256(self._key).digest()
            if guard["key_id"] is not None and not hmac.compare_digest(guard["key_id"], key_id):
                raise ValueError("tts_fingerprint_key_mismatch")
            if guard["owner_id"] and guard["lease_ms"] > timestamp:
                raise ValueError("tts_store_already_owned")
            cursor.execute("UPDATE tts_queue_guard SET owner_id=%s, lease_ms=%s, key_id=%s WHERE id=1",
                           (self._id, timestamp + LEASE_MS, key_id))

            # 旧ノードの実行分は再送せず終端にする。待機分は先に時限を判定し、残りをプロファイルで確認する。
            purge_ms = self._job_expiry(timestamp)
            cursor.execute(
                """UPDATE tts_jobs SET state=CASE WHEN cancel_requested=1 THEN 'cancelled' ELSE 'failed' END,
                   error=CASE WHEN cancel_requested=1 THEN 'cancelled' ELSE 'worker_interrupted' END,
                   synthesis_text=NULL, finished_ms=%s, purge_ms=%s WHERE state='running'""",
                (timestamp, purge_ms),
            )
            self._expire_inputs(cursor, timestamp)
            cursor.execute(
                """UPDATE tts_jobs SET state='failed', error='profile_changed',
                   synthesis_text=NULL, finished_ms=%s, purge_ms=%s WHERE state='queued' AND profile<>%s""",
                (timestamp, purge_ms, self.profile),
            )

    def start_heartbeat(self, stop_worker) -> None:
        """長い供給元要求の最中でもリースを更新し、喪失時はワーカーに停止を通知する。"""
        def maintain():
            """一定周期でガードと TTL を確認し、DB エラーで実行を止める。"""
            # 最初に期限を整理し、その間隔に達しない回ではリースだけを更新する。
            next_sweep = 0.0
            while not self._stop.is_set():
                try:
                    if time.monotonic() >= next_sweep:
                        self.purge_expired()
                        next_sweep = time.monotonic() + self.retention.sweep_seconds
                    else:
                        with self._transaction():
                            pass
                except StoreUnavailable:
                    stop_worker()
                    return
                except Exception:
                    # 更新処理自体の異常でも所有権を仮定しない。停止と再取得の経路を統一する。
                    logging.error("TTS lease maintenance failed, stopping the worker")
                    stop_worker()
                    return

                # 停止通知は待ち時間を中断し、長い保持間隔の間もリースを確認する。
                self._stop.wait(min(HEARTBEAT_SECONDS, self.retention.sweep_seconds))

        self._heartbeat = threading.Thread(target=maintain, name="tts-mysql-lease")
        self._heartbeat.start()

    def close(self) -> None:
        """更新スレッドを停止し、自分がまだ所有するリースだけを解放する。"""
        if self._stop.is_set():
            return

        # リース更新スレッドを止めてから所有権を手放し、停止中に更新が割り込まないようにする。
        self._stop.set()
        if self._heartbeat is not None:
            self._heartbeat.join()
        self._status_reader.close()
        self._audio_reader.close()
        try:
            with self._transaction() as (cursor, _, _):
                cursor.execute("UPDATE tts_queue_guard SET owner_id=NULL, lease_ms=0 WHERE id=1")
        except StoreUnavailable:
            pass
        finally:
            if self._db.open:
                self._db.close()

    # ハッシュ用途を分離し、短い本文や呼び出し側のキーの平文を保存しない。
    def _digest(self, purpose: str, *values) -> bytes:
        encoded = json.dumps([purpose, *values], ensure_ascii=True, separators=(",", ":")).encode("ascii")
        return hmac.digest(self._key, encoded, "sha256")

    def _job_expiry(self, timestamp: int) -> int:
        return timestamp + self.retention.job_seconds * 1000

    # 時限に達した待機ジョブを終端にし、期限切れの実行ジョブの DB 内の本文も消去する。
    def _expire_inputs(self, cursor, timestamp: int) -> None:
        cursor.execute(
            """UPDATE tts_jobs SET state='expired', error='deadline_exceeded',
               synthesis_text=NULL, finished_ms=%s, purge_ms=%s WHERE state='queued' AND deadline_ms<=%s""",
            (timestamp, self._job_expiry(timestamp), timestamp),
        )
        cursor.execute(
            "UPDATE tts_jobs SET synthesis_text=NULL WHERE state='running' AND input_expiry_ms<=%s",
            (timestamp,),
        )

    def submit(self, consumer: str, key: str, request: JobRequest, accepted_ms: int) -> tuple[str, bool]:
        """冪等再送を確定するか一件受付し、ID と再送フラグを返す。"""
        with self._transaction() as (cursor, guard, timestamp):
            self._expire_inputs(cursor, timestamp)
            return self._insert(cursor, guard, timestamp, consumer, key, request, accepted_ms)

    # 呼出側の乱数と認証主体から非公開ジョブの ID を復元する。通常の依頼キーとは別の用途にする。
    def _private_id(self, consumer: str, handle: str) -> str:
        return self._digest("private-job-v1", consumer, handle)[:16].hex()

    def submit_private(
        self, consumer: str, handle: str, command: JobRequest, accepted_ms: int,
    ) -> tuple[str, bool]:
        """同じ非公開キーを一回だけ受け付ける。消去開始後と新規受付期間外は再生成しない。"""
        job_id = self._private_id(consumer, handle)
        with self._transaction() as (cursor, guard, timestamp):
            # 期限と停止印を同じロック下で検査する。古い転送が消去完了後に届いても実行できない。
            issued = int(handle.split(".")[2])
            if not issued - 30_000 <= timestamp < issued + 300_000:
                raise RequestError("private_window_closed")
            cursor.execute("SELECT 1 FROM tts_private_deletions WHERE job_id=%s", (job_id,))
            if cursor.fetchone():
                raise RequestError("private_closed")

            # 独立したキャッシュと受付キーを使い、共通の待機上限・時限・冪等検査をそのまま適用する。
            self._expire_inputs(cursor, timestamp)
            return self._insert(cursor, guard, timestamp, consumer, handle, command, accepted_ms,
                                private_id=job_id)

    def find_private(self, consumer: str, handle: str) -> str | None:
        """送信結果が不明なときに元の ID だけを復元する。新しい合成やキュー通知は行わない。"""
        job_id = self._private_id(consumer, handle)
        with self._transaction() as (cursor, _, timestamp):
            cursor.execute(
                "SELECT job_id FROM tts_jobs WHERE job_id=%s AND consumer=%s AND request_key=%s "
                "AND (purge_ms IS NULL OR purge_ms>%s)",
                (job_id, consumer, self._digest("private-request-v1", consumer, handle), timestamp),
            )
            return job_id if cursor.fetchone() else None

    def private_deletion(
        self, consumer: str, handle: str, operation: str, *, erase: bool,
    ) -> tuple[str, bool] | None:
        """同じ消去操作に限って再確認する。実行中または本文・親・断片が残る間は完了を返さない。"""
        job_id = self._private_id(consumer, handle)
        proof = self._digest("private-deletion-v1", consumer, handle, operation)
        with self._transaction() as (cursor, _, timestamp):
            # POST と同じガードで先行する消去も記録し、応答喪失時は同一操作に限って再試行する。
            cursor.execute("SELECT operation_key FROM tts_private_deletions WHERE job_id=%s", (job_id,))
            previous = cursor.fetchone()
            if previous:
                if not hmac.compare_digest(previous["operation_key"], proof):
                    raise RequestError("private_operation_conflict")
            elif not erase:
                return None
            else:
                if int(handle.split(".")[2]) > timestamp + 30_000:
                    raise RequestError("private_window_closed")
                cursor.execute("INSERT INTO tts_private_deletions (job_id,operation_key,purge_ms) "
                               "VALUES (%s,%s,%s)", (job_id, proof, self._job_expiry(timestamp)))

            # 論理 TTL では判定しない。所有者・依頼キー・専有成果物の不整合では消去せずに閉じる。
            cursor.execute("SELECT consumer,request_key,artifact_id FROM tts_jobs WHERE job_id=%s", (job_id,))
            job = cursor.fetchone()
            if job and (job["consumer"] != consumer or job["artifact_id"] not in (None, job_id)
                        or job["request_key"] != self._digest("private-request-v1", consumer, handle)):
                raise RequestError("private_identity_conflict")
            cursor.execute("SELECT cache_key FROM tts_audio WHERE artifact_id=%s", (job_id,))
            audio = cursor.fetchone()
            if audio and audio["cache_key"] != self._digest("private-audio-v1", consumer, handle):
                raise RequestError("private_identity_conflict")

            # 依頼なしでも停止印を先に確定する。取消し後の遅い成功は finish が破棄する。
            if erase:
                self._cancel(cursor, job_id, timestamp)
                self._delete_artifact(cursor, job_id)
            cursor.execute(
                """SELECT EXISTS(SELECT 1 FROM tts_jobs WHERE job_id=%s
                                 AND (synthesis_text IS NOT NULL OR state IN ('queued','running')))
                       OR EXISTS(SELECT 1 FROM tts_audio WHERE artifact_id=%s)
                       OR EXISTS(SELECT 1 FROM tts_audio_segments WHERE artifact_id=%s) AS pending""",
                (job_id, job_id, job_id),
            )
            return job_id, not cursor.fetchone()["pending"]

    def submit_playback_batch(
        self, commands: list[tuple[str, JobRequest]], accepted_ms: int,
    ) -> tuple[list[dict], bool]:
        """検査済みの小説再生を一取引で受付し、新しい未完了の文だけに同じ合成候補を付ける。"""
        items = []
        duplicate = True
        receipt = uuid.uuid4().hex
        context = self._digest("novel-joined-v1", [command.text for _, command in commands]).hex()

        # すべての文の公開キー・内容・空き枠を同じガード下で確認し、エラー時は全体を戻す。
        with self._transaction() as (cursor, guard, timestamp):
            self._expire_inputs(cursor, timestamp)
            queued = self._queue_new_group(cursor, guard, commands, accepted_ms, timestamp, receipt, context)
            if queued is not None:
                return queued, False

            # 冪等な再送、キャッシュの再利用、部分的な受付の判定は文単位に維持する。
            for index, (key, request) in enumerate(commands):
                job_id, existing = self._insert(
                    cursor, guard, timestamp, "novel", key, request, accepted_ms, (context, index),
                )
                row = self._visible(cursor, "novel", job_id, timestamp)
                items.append({"key": key, **job_status_view(row, "novel", job_id)})
                if not existing:
                    duplicate = False
                    if row["state"] == "queued":
                        # 再起動後も同じ受付の連続部分のみ合成する。観測値は完了時に実測で置換する。
                        planned = {
                            **asdict(ProviderMetrics()), "requested_group": receipt,
                            "requested_count": len(commands), "requested_index": index,
                        }
                        cursor.execute("UPDATE tts_jobs SET provider_metrics=%s WHERE job_id=%s",
                                       (json.dumps(planned), job_id))

        return items, duplicate

    # 新規グループと従来の再受付で、全く同じ要求・内容・音声の識別子を使う。
    def _keys(
        self, consumer: str, key: str, request: JobRequest, group: tuple[str, int] | None,
    ) -> tuple[bytes, bytes, bytes]:
        fields = (request.text, request.language, request.voice, request.speed_milli)
        # 同じ一文でも文脈や位置が違う分割音声は単独合成・別の組から参照しない。
        if group is not None:
            fields += ("novel-joined-v1", *group)
        request_key = self._digest("request", consumer, key)
        fingerprint = self._digest("content", consumer, *fields)
        cache_key = self._digest("audio", consumer, self.profile, FORMATS[consumer], *fields)
        return request_key, fingerprint, cache_key

    # ガード下で全員が新規かつ未生成の場合だけ、連番をまとめて確保する。
    # 一件でも既存なら期限・別名・優先度・冪等性を扱う従来の処理へ書込み前に戻す。
    def _queue_new_group(
        self, cursor, guard, commands, accepted_ms: int, timestamp: int, receipt: str, context: str,
    ) -> list[dict] | None:
        count = len(commands)
        if not 2 <= count <= MAX_PLAYBACK_ITEMS:
            return None
        keys = [
            self._keys("novel", key, request, (context, index))
            for index, (key, request) in enumerate(commands)
        ]
        request_keys, _, cache_keys = zip(*keys)
        if len(set(request_keys)) != count:
            return None
        cursor.execute(
            "SELECT 1 FROM tts_jobs WHERE consumer='novel' AND request_key IN %s LIMIT 1",
            (request_keys,),
        )
        if cursor.fetchone():
            return None
        cursor.execute(
            "SELECT 1 FROM tts_audio WHERE cache_key IN %s AND expires_ms>%s LIMIT 1",
            (cache_keys, timestamp),
        )
        if cursor.fetchone():
            return None

        # 入力の保持期間と上限は同じ DB 時刻で判定し、部分的な受付を行わない。
        expiry = accepted_ms + self.retention.input_seconds * 1000
        deadlines = [min(request.deadline_ms, expiry) for _, request in commands]
        if min(deadlines) <= timestamp:
            raise RequestError("invalid_deadline")
        cursor.execute("SELECT COUNT(*) AS pending FROM tts_jobs WHERE state='queued'")
        if cursor.fetchone()["pending"] + count > self.max_pending:
            raise RequestError("queue_full")

        # 一つの INSERT にまとめる。保存後も受付時刻と応答順を変えず、内部のグループ ID は返さない。
        values = []
        items = []
        for index, (key, request) in enumerate(commands):
            job_id = uuid.uuid4().hex
            plan = {
                **asdict(ProviderMetrics()), "requested_group": receipt,
                "requested_count": count, "requested_index": index,
            }
            values.append((
                job_id, "novel", *keys[index], self.profile, request.text, request.language, request.voice,
                request.speed_milli, request.priority, guard["sequence_no"] + index + 1, deadlines[index],
                expiry, "queued", accepted_ms, json.dumps(plan),
            ))
            row = {
                "state": "queued", "profile": self.profile, "deadline_ms": deadlines[index],
                "created_ms": accepted_ms, "started_ms": None, "finished_ms": None, "error": None,
                "cancel_requested": False, "cache_hit": False, "adapter_ms": None, "encode_ms": None,
                "provider_metrics": None,
            }
            items.append({"key": key, **job_status_view(row, "novel", job_id)})
        cursor.execute("UPDATE tts_queue_guard SET sequence_no=%s WHERE id=1", (guard["sequence_no"] + count,))
        cursor.executemany(
            """INSERT INTO tts_jobs (job_id, consumer, request_key, request_fingerprint, cache_key, profile,
               synthesis_text, language, voice, speed_milli, priority, sequence_no, deadline_ms,
               input_expiry_ms, state, created_ms, provider_metrics)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            values,
        )
        return items

    # キューガードを保持し、文ごとの公開キー・保存期限・受付順を単独申請と共通にする。
    def _insert(
        self, cursor, guard, timestamp: int, consumer: str, key: str, request: JobRequest, accepted_ms: int,
        group: tuple[str, int] | None = None, *, private_id: str | None = None,
    ) -> tuple[str, bool]:
        request_key, fingerprint, cache_key = self._keys(consumer, key, request, group)
        # 個別のキーは通常の受付・共有キャッシュ・別の非公開ハンドルと一致させない。
        if private_id is not None:
            request_key = self._digest("private-request-v1", consumer, key)
            cache_key = self._digest("private-audio-v1", consumer, key)
        cursor.execute("SELECT job_id, request_fingerprint, state, purge_ms, artifact_id FROM tts_jobs "
                       "WHERE consumer=%s AND request_key=%s", (consumer, request_key))
        existing = cursor.fetchone()
        if private_id is not None and existing and (
            existing["job_id"] != private_id
            or (existing["purge_ms"] is not None and existing["purge_ms"] <= timestamp)
        ):
            raise RequestError("private_closed")
        if existing and existing["purge_ms"] is not None and existing["purge_ms"] <= timestamp:
            # 受付キー再利用でも、期限を過ぎた成果物を先に消してから古い所有情報を消す。
            if artifact_id := existing["artifact_id"]:
                cursor.execute("SELECT 1 FROM tts_audio WHERE artifact_id=%s AND expires_ms<=%s",
                               (artifact_id, timestamp))
                if cursor.fetchone():
                    self._delete_artifact(cursor, artifact_id)
            cursor.execute("DELETE FROM tts_jobs WHERE job_id=%s", (existing["job_id"],))
            existing = None

        # 優先度・時限だけを前倒しでき、入力撤去後も内容変更は衝突として扱う。
        if existing:
            if not hmac.compare_digest(existing["request_fingerprint"], fingerprint):
                raise RequestError("idempotency_conflict")
            if existing["state"] == "queued" and request.deadline_ms > timestamp:
                cursor.execute(
                    """UPDATE tts_jobs SET priority=LEAST(priority,%s), deadline_ms=LEAST(deadline_ms,%s)
                       WHERE job_id=%s""",
                    (request.priority, request.deadline_ms, existing["job_id"]),
                )
            return existing["job_id"], True

        # 新規分だけ合成時限を本文の保管期限で切る。先にキャッシュを調べ、音声があれば待機枠を消費しない。
        input_expiry = accepted_ms + self.retention.input_seconds * 1000
        deadline = min(request.deadline_ms, input_expiry)
        if deadline <= timestamp:
            raise RequestError("invalid_deadline")
        cursor.execute("SELECT artifact_id FROM tts_audio WHERE cache_key=%s AND expires_ms>%s",
                       (cache_key, timestamp))
        cached = cursor.fetchone()
        if not cached:
            cursor.execute("SELECT COUNT(*) AS pending FROM tts_jobs WHERE state='queued'")
            if cursor.fetchone()["pending"] >= self.max_pending:
                raise RequestError("queue_full")

        # 受付順はガード内の連番で固定し、接続先の自動採番に依存しない。
        job_id, sequence = private_id or uuid.uuid4().hex, guard["sequence_no"] + 1
        guard["sequence_no"] = sequence
        cursor.execute("UPDATE tts_queue_guard SET sequence_no=%s WHERE id=1", (sequence,))
        cursor.execute(
            """INSERT INTO tts_jobs (job_id, consumer, request_key, request_fingerprint, cache_key, profile,
               synthesis_text, language, voice, speed_milli, priority, sequence_no, deadline_ms,
               input_expiry_ms, state, created_ms, finished_ms, purge_ms, artifact_id, cache_hit)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (job_id, consumer, request_key, fingerprint, cache_key, self.profile, None if cached else request.text,
             request.language, request.voice, request.speed_milli, request.priority, sequence, deadline,
             input_expiry, "succeeded" if cached else "queued", accepted_ms, timestamp if cached else None,
             self._job_expiry(timestamp) if cached else None, cached["artifact_id"] if cached else None, int(bool(cached))),
        )
        return job_id, False

    def claim(self) -> ClaimedJob | None:
        """完了した音声を同じ内容に再利用し、残りから一件を優先度順に取得する。"""
        jobs = self._claim((), grouped=False)
        return jobs[0] if jobs else None

    def claim_during_encoding(self, encoding_id: str) -> ClaimedJob | None:
        """変換中の日本語再生が一件だけなら、異なる音声の次の再生を一件取得する。"""
        jobs = self._claim((encoding_id,), grouped=False)
        return jobs[0] if jobs else None

    def claim_playback(self, encoding_ids: tuple[str, ...]) -> tuple[ClaimedJob, ...]:
        """変換中の ID 群を照合し、先頭の一件または同一の受付に属する連続した候補を返す。"""
        return self._claim(encoding_ids, grouped=True)

    # 一括申請以外は従来と同じ順序で一件だけ取得する。
    def _claim(self, encoding_ids: tuple[str, ...], *, grouped: bool) -> tuple[ClaimedJob, ...]:
        with self._transaction() as (cursor, _, timestamp):
            self._expire_inputs(cursor, timestamp)
            cursor.execute(
                """UPDATE tts_jobs j JOIN tts_audio a ON a.cache_key=j.cache_key
                   SET j.state='succeeded', j.synthesis_text=NULL, j.finished_ms=%s,
                       j.purge_ms=%s, j.artifact_id=a.artifact_id, j.cache_hit=1
                   WHERE j.state='queued' AND a.expires_ms>%s""",
                (timestamp, self._job_expiry(timestamp), timestamp),
            )
            # 直前の変換中の行だけは実行中でもよい。キャンセル・期限切れは完了まで待つ。
            cursor.execute(
                """SELECT job_id, consumer, language, priority, cache_key, cancel_requested, deadline_ms
                   FROM tts_jobs WHERE state='running' LIMIT %s""", (MAX_PLAYBACK_ITEMS + 1,)
            )
            running = cursor.fetchall()
            if ({row["job_id"] for row in running} != set(encoding_ids)
                    or any(not self._japanese_playback(row) or row["cancel_requested"]
                           or row["deadline_ms"] <= timestamp for row in running)):
                return ()

            cursor.execute(
                """SELECT job_id, consumer, synthesis_text AS text, language, voice, speed_milli,
                          priority, deadline_ms, cache_key, provider_metrics
                   FROM tts_jobs WHERE state='queued'
                   ORDER BY priority,deadline_ms,created_ms,sequence_no LIMIT %s""",
                (MAX_PLAYBACK_ITEMS if grouped else 1,),
            )
            rows = cursor.fetchall()
            if not rows or (running and not self._japanese_playback(rows[0])):
                return ()

            # 別の利用者・順番・再生グループを飛び越さない。同一音声の別名は保存確定を待つ。
            first = json.loads(rows[0]["provider_metrics"] or "{}")
            receipt = first.get("requested_group")
            cache_keys = {row["cache_key"] for row in running}
            selected = []
            for row in rows:
                plan = json.loads(row.pop("provider_metrics") or "{}")
                if selected and (
                    receipt is None or plan.get("requested_group") != receipt
                    or plan.get("requested_index") != first["requested_index"] + len(selected)
                    or not self._japanese_playback(row)
                ):
                    break
                cache_key = row.pop("cache_key")
                if cache_key in cache_keys:
                    break
                cache_keys.add(cache_key)
                selected.append(ClaimedJob(**row))

            # キャッシュ済み・取消・失効で一部だけを合成する場合、別の文脈で作った音声を
            # 元の全組のキャッシュに登録しない。冪等な再照会には既存のジョブ ID を使う。
            if not selected:
                return ()
            partial = receipt is not None and len(selected) != first["requested_count"]
            for job in selected:
                if partial:
                    cursor.execute("UPDATE tts_jobs SET cache_key=%s WHERE job_id=%s",
                                   (self._digest("playback-fragment-v1", job.job_id), job.job_id))
            # 取得順の確定後、同一取引の同一時刻で実行状態へ移す。
            cursor.execute("UPDATE tts_jobs SET state='running', started_ms=%s WHERE job_id IN %s",
                           (timestamp, tuple(job.job_id for job in selected)))
            return tuple(selected)

    # 入力言語とモードの検査は変換中と次候補の両方に適用する。
    @staticmethod
    def _japanese_playback(row: dict) -> bool:
        return row["consumer"] == "novel" and row["language"] == "ja" and row["priority"] in (0, 1)

    # 状態を変えても、既存の通常の取消と DELETE content は異なる契約として扱う。
    def _cancel(self, cursor, job_id: str, timestamp: int) -> None:
        cursor.execute(
            """UPDATE tts_jobs SET state='cancelled', error='cancelled', cancel_requested=1,
               synthesis_text=NULL, finished_ms=%s, purge_ms=%s WHERE job_id=%s AND state='queued'""",
            (timestamp, self._job_expiry(timestamp), job_id),
        )
        cursor.execute("UPDATE tts_jobs SET cancel_requested=1, synthesis_text=NULL "
                       "WHERE job_id=%s AND state='running'", (job_id,))

    # 利用者の範囲とメタデータの TTL を全ての参照・停止操作で統一する。
    @staticmethod
    def _visible(cursor, consumer: str, job_id: str, timestamp: int) -> dict | None:
        cursor.execute(
            """SELECT state, profile, deadline_ms, created_ms, started_ms, finished_ms, error, cancel_requested,
                      cache_hit, adapter_ms, encode_ms, provider_metrics, artifact_id
               FROM tts_jobs WHERE consumer=%s AND job_id=%s AND (purge_ms IS NULL OR purge_ms>%s)""",
            (consumer, job_id, timestamp),
        )
        return cursor.fetchone()

    def cancel(self, consumer: str, job_id: str) -> bool:
        """本人の待機または実行ジョブに取消を記録し、成功音声は保持する。"""
        with self._transaction() as (cursor, _, timestamp):
            self._expire_inputs(cursor, timestamp)
            if self._visible(cursor, consumer, job_id, timestamp) is None:
                return False

            self._cancel(cursor, job_id, timestamp)
            return True

    # 親行と分割バイト列は一緒に削除し、旧 ID が将来の音声へ接続することを防ぐ。
    @staticmethod
    def _delete_artifact(cursor, artifact_id: str) -> None:
        cursor.execute("DELETE FROM tts_audio_segments WHERE artifact_id=%s", (artifact_id,))
        cursor.execute("DELETE FROM tts_audio WHERE artifact_id=%s", (artifact_id,))

    def erase_content(self, consumer: str, job_id: str) -> bool:
        """本文を消去して取消し、同じ内部音声を共有する参照からも即時に取得不能にする。"""
        with self._transaction() as (cursor, _, timestamp):
            self._expire_inputs(cursor, timestamp)
            row = self._visible(cursor, consumer, job_id, timestamp)
            if row is None:
                return False

            self._cancel(cursor, job_id, timestamp)
            # 先に本人の可視ジョブで取消を記録する。共有音声の親と全断片を同じ取引で消し、部分結果を残さない。
            if row["artifact_id"]:
                self._delete_artifact(cursor, row["artifact_id"])
            return True

    # 音声の明細は小さく分割する。インデックスに大きなデータを格納しない。
    def _store_audio(self, cursor, job_id: str, cache_key: bytes, audio: bytes, timestamp: int) -> None:
        cursor.execute("SELECT artifact_id FROM tts_audio WHERE cache_key=%s", (cache_key,))
        previous = cursor.fetchone()
        if previous:
            self._delete_artifact(cursor, previous["artifact_id"])
        # 古い音声を除いた後に新しい ID とサイズを登録し、その ID の下に順序付きの断片を保存する。
        cursor.execute("INSERT INTO tts_audio (artifact_id, cache_key, expires_ms, byte_count) VALUES (%s,%s,%s,%s)",
                       (job_id, cache_key, timestamp + self.retention.audio_seconds * 1000, len(audio)))
        for part, offset in enumerate(range(0, len(audio), AUDIO_PART_BYTES)):
            cursor.execute("INSERT INTO tts_audio_segments (artifact_id, part, data) VALUES (%s,%s,%s)",
                           (job_id, part, audio[offset:offset + AUDIO_PART_BYTES]))

    def finish(self, job_id: str, audio: bytes | None, error: str | None, metrics: ProviderMetrics,
               adapter_ms: int | None, encode_ms: int | None) -> None:
        """現在の所有者だけが、原文消去と端末状態・音声を同じ取引で確定できる。"""
        wait_start = time.monotonic()
        with self._transaction() as (cursor, _, timestamp):
            # 変換後の保存待ちに、所有者ガードと DB 時刻の取得までを加える。書込み・確定は含めない。
            if isinstance(metrics, PlaybackMetrics) and metrics.store_wait_ms is not None:
                metrics.store_wait_ms += elapsed_ms(wait_start)
            cursor.execute("SELECT cache_key, deadline_ms, cancel_requested FROM tts_jobs "
                           "WHERE job_id=%s AND state='running'", (job_id,))
            row = cursor.fetchone()
            if row is None:
                return

            # 実行中の行に限り、取消・期限を成功より優先する。遅れた音声を別ジョブへ再利用させない。
            state, artifact_id = "failed", None
            if row["cancel_requested"]:
                state, error = "cancelled", "cancelled"
            elif row["deadline_ms"] <= timestamp:
                state, error = "expired", "deadline_exceeded"
            elif audio is not None and 0 < len(audio) <= MAX_AUDIO_BYTES:
                self._store_audio(cursor, job_id, row["cache_key"], audio, timestamp)
                state, artifact_id = "succeeded", job_id
            elif audio is not None:
                error = "invalid_audio_size"
            # 音声が確定する取引で本文を消去し、終端状態と計測値も揃えて公開する。
            cursor.execute(
                """UPDATE tts_jobs SET state=%s, error=%s, synthesis_text=NULL, finished_ms=%s, purge_ms=%s,
                   artifact_id=%s, adapter_ms=%s, encode_ms=%s, provider_metrics=%s WHERE job_id=%s""",
                (state, error, timestamp, self._job_expiry(timestamp), artifact_id,
                 adapter_ms, encode_ms, json.dumps(asdict(metrics)), job_id),
            )

    # 他主体と未作成は同じ未検出扱いにし、リース喪失は未検出に変換しない。
    def _snapshot(self, cursor, consumer: str, job_id: str) -> dict | None:
        if self._lost.is_set() or self._stop.is_set():
            raise StoreUnavailable("tts_store_unavailable")
        cursor.execute(
            """SELECT g.owner_id, g.schema_version, g.lease_ms,
                      CAST(UNIX_TIMESTAMP(CURRENT_TIMESTAMP(3)) * 1000 AS UNSIGNED) AS ms,
                      j.state, j.profile, j.deadline_ms, j.created_ms, j.started_ms, j.finished_ms,
                      j.error, j.cancel_requested, j.cache_hit, j.adapter_ms, j.encode_ms,
                      j.provider_metrics, j.artifact_id, j.purge_ms, a.expires_ms, a.byte_count
               FROM tts_queue_guard g
               LEFT JOIN tts_jobs j ON j.job_id=%s AND j.consumer=%s
               LEFT JOIN tts_audio a ON a.artifact_id=j.artifact_id AND a.cache_key=j.cache_key
               WHERE g.id=1""",
            (job_id, consumer),
        )
        row = cursor.fetchone()
        if (not row or row["schema_version"] != SCHEMA_VERSION or row["owner_id"] != self._id
                or row["lease_ms"] <= row["ms"] or self._lost.is_set()):
            self._lost.set()
            raise StoreUnavailable("tts_store_unavailable")
        if row["state"] is None or (row["purge_ms"] is not None and row["purge_ms"] <= row["ms"]):
            return None
        return row

    # 再接続は読取ロック解放後の一回だけ。再取得時も DB 時刻・所有権・利用者を最初から照合する。
    def _read_current(self, read, consumer: str, job_id: str):
        try:
            return read(consumer, job_id)
        except _ReadDisconnected:
            if self._stop.is_set() or self._lost.is_set():
                raise
        return read(consumer, job_id)

    # 期限切れ行の更新を再試行の範囲に入れない。
    def _status_snapshot(self, consumer: str, job_id: str) -> dict | None:
        with self._status_reader.cursor() as cursor:
            return self._snapshot(cursor, consumer, job_id)

    def status(self, consumer: str, job_id: str) -> dict | None:
        """本人の状態を参照し、時限を過ぎた待機行だけは更新側で失効を確定する。"""
        row = self._read_current(self._status_snapshot, consumer, job_id)

        # 読取ロックを解放してから再判定する。先に取消・実行が確定した場合は上書きしない。
        if row and row["state"] == "queued" and row["deadline_ms"] <= row["ms"]:
            with self._transaction() as (cursor, _, timestamp):
                self._expire_inputs(cursor, timestamp)
                row = self._visible(cursor, consumer, job_id, timestamp)
        return job_status_view(row, consumer, job_id) if row else None

    # 取得前後に同じ認可・失効規則を使い、取消済みや欠損した成果物を公開しない。
    @staticmethod
    def _readable(row: dict | None) -> bool:
        return bool(row and row["state"] == "succeeded" and not row["cancel_requested"]
                    and row["artifact_id"] and row["expires_ms"] is not None
                    and row["expires_ms"] > row["ms"] and 0 < row["byte_count"] <= MAX_AUDIO_BYTES)

    def audio(self, consumer: str, job_id: str) -> bytes | None:
        """本人の完全な音声だけを返す。読取中に削除・失効・所有者交代があれば破棄する。"""
        return self._read_current(self._audio_snapshot, consumer, job_id)

    # 断片や最終確認の途中で切断された場合も、前の接続で取得したバイト列を流用しない。
    def _audio_snapshot(self, consumer: str, job_id: str) -> bytes | None:
        with self._audio_reader.cursor() as cursor:
            row = self._snapshot(cursor, consumer, job_id)
            if not self._readable(row):
                return None

            # 断片の転送中も更新・取消・状態照会は別の接続で処理できる。
            cursor.execute("SELECT part, data FROM tts_audio_segments WHERE artifact_id=%s ORDER BY part",
                           (row["artifact_id"],))
            parts = cursor.fetchall()
            if any(part["part"] != index for index, part in enumerate(parts)):
                return None
            audio = b"".join(part["data"] for part in parts)

            # 共有キャッシュの差替えや別名からの削除を最終照会で検出し、旧バイト列を渡さない。
            current = self._snapshot(cursor, consumer, job_id)
            if (not self._readable(current) or current["artifact_id"] != row["artifact_id"]
                    or len(audio) != current["byte_count"] or len(audio) != row["byte_count"]):
                return None
            return audio

    def purge_expired(self) -> tuple[int, int]:
        """期限切れ本文を消去し、音声8件・端末メタデータ512件まで物理削除する。"""
        with self._transaction() as (cursor, _, timestamp):
            self._expire_inputs(cursor, timestamp)
            # 本文の可視期限処理を先に行い、物理削除は取引内の作業量を制限して分割する。
            cursor.execute("SELECT artifact_id FROM tts_audio WHERE expires_ms<=%s ORDER BY expires_ms LIMIT 8",
                           (timestamp,))
            artifacts = cursor.fetchall()
            for artifact in artifacts:
                self._delete_artifact(cursor, artifact["artifact_id"])
            # 音声の回収が上限で次回へ残った場合は、その消去元を識別できるジョブ行も残す。
            cursor.execute(
                """DELETE FROM tts_jobs
                   WHERE purge_ms<=%s AND NOT EXISTS (
                       SELECT 1 FROM tts_audio WHERE tts_audio.artifact_id=tts_jobs.artifact_id
                   )
                   ORDER BY purge_ms LIMIT 512""",
                (timestamp,),
            )
            removed = cursor.rowcount

            # 再送可能期間より長く停止印を保つ。未終端の実行があれば次の巡回で再確認する。
            if self._private_jobs:
                cursor.execute(
                    """DELETE FROM tts_private_deletions
                       WHERE purge_ms<=%s AND NOT EXISTS (
                           SELECT 1 FROM tts_jobs WHERE tts_jobs.job_id=tts_private_deletions.job_id
                       )
                       ORDER BY purge_ms LIMIT 512""",
                    (timestamp,),
                )
            return len(artifacts), removed
