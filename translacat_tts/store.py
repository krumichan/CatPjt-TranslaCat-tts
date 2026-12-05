"""永続キューと音声を同じトランザクションで管理する。"""

import hashlib
import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Protocol

from .contract import FORMATS, ClaimedJob, JobRequest, ProviderMetrics, RequestError, now_ms


SCHEMA_VERSION = 1
APPLICATION_ID = 0x54435453
SCHEMA = """
CREATE TABLE IF NOT EXISTS audio (cache_key TEXT PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, consumer TEXT NOT NULL, request_key TEXT NOT NULL,
    cache_key TEXT NOT NULL, profile TEXT NOT NULL, text TEXT NOT NULL, language TEXT NOT NULL,
    voice TEXT NOT NULL, speed_milli INTEGER NOT NULL, priority INTEGER NOT NULL, deadline_ms INTEGER NOT NULL,
    state TEXT NOT NULL, created_ms INTEGER NOT NULL, started_ms INTEGER, finished_ms INTEGER,
    cache_hit INTEGER NOT NULL DEFAULT 0, error TEXT, adapter_ms INTEGER, encode_ms INTEGER,
    provider_metrics TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0, UNIQUE (consumer, request_key)
);
CREATE INDEX IF NOT EXISTS job_order ON jobs (state, priority, deadline_ms, created_ms);
"""


class JobStore(Protocol):
    """合成サービス自身が所有する状態・音声・一回分の計測値の保存境界。"""

    def submit(self, consumer: str, key: str, request: JobRequest, accepted_ms: int) -> tuple[str, bool]:
        """利用者範囲の冪等キーを確定し、ジョブ ID と再受付フラグを返す。"""

    def claim(self) -> ClaimedJob | None:
        """期限と優先度に従って一件を原子的に取得し、実行中に進める。"""

    def cancel(self, consumer: str, job_id: str) -> bool:
        """本人の可視ジョブに停止を記録する。"""

    def finish(self, job_id: str, audio: bytes | None, error: str | None, metrics: ProviderMetrics,
               adapter_ms: int | None, encode_ms: int | None) -> None:
        """時限と停止要求を再確認し、結果または失敗と計測値を一緒に確定する。"""

    def status(self, consumer: str, job_id: str) -> dict | None:
        """本人のジョブ状態を返す。"""

    def audio(self, consumer: str, job_id: str) -> bytes | None:
        """本人の確定済みオーディオを返す。"""


class StoreUnavailable(RuntimeError):
    """永続ストアに安全に接続できないか、実行権限を喪失した。"""


def job_status_view(row: Mapping[str, Any], consumer: str, job_id: str) -> dict:
    """DB 方言に依存しない既存の HTTP ステータスと課金観測値を形成する。"""
    # キャッシュや未派送には追加費用がなく、他の不明値は null のままにする。
    started, finished = row["started_ms"], row["finished_ms"]
    provider_metrics = json.loads(row["provider_metrics"]) if row["provider_metrics"] else asdict(ProviderMetrics())
    if row["cache_hit"] or (started is None and finished is not None):
        provider_metrics["provider_cost_usd_micros"] = 0
    created = row["created_ms"]
    queue_end = started if started is not None else finished
    return {
        "job_id": job_id, "state": row["state"], "format": FORMATS[consumer], "profile": row["profile"],
        "cache_hit": bool(row["cache_hit"]), "deadline_ms": row["deadline_ms"], "error": row["error"],
        "accepted_ms": created, "started_ms": started, "finished_ms": finished,
        "cancel_requested": bool(row["cancel_requested"]),
        "metrics": {
            "queue_ms": max(0, queue_end - created) if queue_end is not None else None,
            "total_ms": max(0, finished - created) if finished is not None else None,
            "adapter_ms": row["adapter_ms"], "encode_ms": row["encode_ms"], **provider_metrics,
        },
    }


class Store:
    """単一サービスプロセスの永続ストア。"""

    def __init__(self, path: Path, profile: str, max_pending: int):
        """DB の排他的所有権を取得し、前回中断された試行を終端に確定する。"""
        self.profile = profile
        self.max_pending = max_pending
        self._lock = threading.RLock()
        self._owner = sqlite3.connect(path.with_suffix(path.suffix + ".owner"), timeout=0)
        try:
            self._owner.execute("BEGIN EXCLUSIVE")
            self._db = sqlite3.connect(path, check_same_thread=False)
            try:
                self._db.row_factory = sqlite3.Row
                self._open_schema()
                self._recover()
            except BaseException:
                self._db.close()
                raise
        except BaseException:
            self._owner.close()
            raise

    # TTS の専用スキーマだけを初期化し、別サービスの SQLite を誤って使用しない。
    def _open_schema(self) -> None:
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        identity = self._db.execute("PRAGMA application_id").fetchone()[0]
        if identity == APPLICATION_ID and version == SCHEMA_VERSION:
            return
        occupied = self._db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name NOT GLOB 'sqlite_*' LIMIT 1"
        ).fetchone()
        if identity or version or occupied:
            raise ValueError("unsupported_tts_schema")
        self._db.executescript(
            f"BEGIN IMMEDIATE; {SCHEMA} PRAGMA application_id = {APPLICATION_ID}; "
            f"PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;"
        )

    # 一つの接続に対する操作とコミットを同じロックで囲む。
    @contextmanager
    def _transaction(self):
        with self._lock, self._db:
            yield self._db

    # 実行中の再送や新しい供給元での旧ジョブの生成を防ぐ。
    def _recover(self) -> None:
        with self._transaction() as db:
            timestamp = now_ms()
            db.execute(
                """UPDATE jobs SET state = CASE WHEN cancel_requested = 1 THEN 'cancelled' ELSE 'failed' END,
                   finished_ms = ?, error = CASE WHEN cancel_requested = 1 THEN 'cancelled'
                   ELSE 'worker_interrupted' END WHERE state = 'running'""",
                (timestamp,),
            )
            self._expire(db, timestamp)
            db.execute(
                """UPDATE jobs SET state = 'failed', finished_ms = ?, error = 'profile_changed'
                   WHERE state = 'queued' AND profile <> ?""",
                (timestamp, self.profile),
            )

    def close(self) -> None:
        """ワーカーと API の停止後に DB と所有権を解放する。"""
        self._db.close()
        self._owner.close()

    def submit(self, consumer: str, key: str, request: JobRequest, accepted_ms: int) -> tuple[str, bool]:
        """同じキーを再利用するか新規ジョブを作成し、ID と再受付フラグを返す。"""
        # スケジュールから独立した合成キーで、同じ内容の成功音声だけを共有する。
        parameters = [consumer, self.profile, FORMATS[consumer], request.language, request.voice,
                      request.speed_milli, request.text]
        cache_key = hashlib.sha256(json.dumps(parameters, ensure_ascii=True).encode("ascii")).hexdigest()
        with self._transaction() as db:
            timestamp = now_ms()
            self._expire(db, timestamp)
            existing = db.execute(
                "SELECT * FROM jobs WHERE consumer = ? AND request_key = ?", (consumer, key)
            ).fetchone()
            if existing:
                if (existing["text"], existing["language"], existing["voice"], existing["speed_milli"]) != (
                    request.text, request.language, request.voice, request.speed_milli
                ):
                    raise RequestError("idempotency_conflict")
                if existing["state"] == "queued" and request.deadline_ms > timestamp:
                    db.execute(
                        "UPDATE jobs SET priority = min(priority, ?), deadline_ms = min(deadline_ms, ?) WHERE job_id = ?",
                        (request.priority, request.deadline_ms, existing["job_id"]),
                    )
                return existing["job_id"], True
            if request.deadline_ms <= timestamp:
                raise RequestError("invalid_deadline")

            # キャッシュを利用する要求はキュー容量を消費しない。
            cached = db.execute("SELECT 1 FROM audio WHERE cache_key = ?", (cache_key,)).fetchone() is not None
            pending = db.execute("SELECT count(*) FROM jobs WHERE state = 'queued'").fetchone()[0]
            if not cached and pending >= self.max_pending:
                raise RequestError("queue_full")
            job_id = uuid.uuid4().hex
            db.execute(
                """INSERT INTO jobs (
                    job_id, consumer, request_key, cache_key, profile, text, language, voice, speed_milli, priority,
                    deadline_ms, state, created_ms, finished_ms, cache_hit
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (job_id, consumer, key, cache_key, self.profile, request.text, request.language, request.voice,
                 request.speed_milli, request.priority, request.deadline_ms, "succeeded" if cached else "queued", accepted_ms,
                 timestamp if cached else None, int(cached)),
            )
            return job_id, False

    # ワーカーが取得しなかった期限切れジョブも終端に進める。
    @staticmethod
    def _expire(db: sqlite3.Connection, timestamp: int) -> None:
        db.execute(
            """UPDATE jobs SET state = 'expired', finished_ms = ?, error = 'deadline_exceeded'
               WHERE state = 'queued' AND deadline_ms <= ?""",
            (timestamp, timestamp),
        )

    def claim(self) -> ClaimedJob | None:
        """優先度、時限、受付順に生成が必要なジョブを最大一件選ぶ。"""
        with self._transaction() as db:
            timestamp = now_ms()
            self._expire(db, timestamp)

            # 前の試行で完成した同じ内容を先に解決する。
            db.execute(
                """UPDATE jobs SET state = 'succeeded', finished_ms = ?, cache_hit = 1
                   WHERE state = 'queued' AND EXISTS (SELECT 1 FROM audio WHERE audio.cache_key = jobs.cache_key)""",
                (timestamp,),
            )
            row = db.execute(
                """SELECT * FROM jobs WHERE state = 'queued' ORDER BY priority, deadline_ms, created_ms, rowid LIMIT 1"""
            ).fetchone()
            if row:
                db.execute(
                    "UPDATE jobs SET state = 'running', started_ms = ? WHERE job_id = ?", (timestamp, row["job_id"])
                )
                return ClaimedJob(**{field: row[field] for field in ClaimedJob.__dataclass_fields__})
            return None

    def cancel(self, consumer: str, job_id: str) -> bool:
        """待機中は即時、実行中は停止要求として記録し、可視な ID かを返す。"""
        with self._transaction() as db:
            timestamp = now_ms()
            self._expire(db, timestamp)
            db.execute(
                """UPDATE jobs SET state = 'cancelled', finished_ms = ?, error = 'cancelled', cancel_requested = 1
                   WHERE consumer = ? AND job_id = ? AND state = 'queued'""",
                (timestamp, consumer, job_id),
            )
            db.execute(
                "UPDATE jobs SET cancel_requested = 1 WHERE consumer = ? AND job_id = ? AND state = 'running'",
                (consumer, job_id),
            )
            return db.execute(
                "SELECT 1 FROM jobs WHERE consumer = ? AND job_id = ?", (consumer, job_id)
            ).fetchone() is not None

    def finish(
        self, job_id: str, audio: bytes | None, error: str | None, metrics: ProviderMetrics,
        adapter_ms: int | None, encode_ms: int | None,
    ) -> None:
        """停止と時限を再確認し、音声と終端状態を一緒にコミットする。"""
        with self._transaction() as db:
            current = db.execute(
                "SELECT cancel_requested, deadline_ms, cache_key FROM jobs WHERE job_id = ? AND state = 'running'",
                (job_id,),
            ).fetchone()
            if current is None:
                return
            timestamp = now_ms()
            if current["cancel_requested"]:
                state, error = "cancelled", "cancelled"
            elif timestamp >= current["deadline_ms"]:
                state, error = "expired", "deadline_exceeded"
            elif audio is not None:
                state = "succeeded"
                db.execute("INSERT OR IGNORE INTO audio VALUES (?, ?)", (current["cache_key"], audio))
            else:
                state = "failed"
            db.execute(
                """UPDATE jobs SET state = ?, error = ?, finished_ms = ?, adapter_ms = ?, encode_ms = ?,
                   provider_metrics = ? WHERE job_id = ?""",
                (state, error, timestamp, adapter_ms, encode_ms, json.dumps(asdict(metrics)), job_id),
            )

    def status(self, consumer: str, job_id: str) -> dict | None:
        """要求者自身の状態と試行の集計を返す。"""
        with self._transaction() as db:
            self._expire(db, now_ms())
            row = db.execute("SELECT * FROM jobs WHERE consumer = ? AND job_id = ?", (consumer, job_id)).fetchone()
        return job_status_view(dict(row), consumer, job_id) if row else None

    def audio(self, consumer: str, job_id: str) -> bytes | None:
        """本人の成功した音声バイト列を取得する。"""
        with self._transaction() as db:
            row = db.execute(
                """SELECT audio.data FROM jobs JOIN audio USING (cache_key)
                   WHERE consumer = ? AND job_id = ? AND state = 'succeeded'""",
                (consumer, job_id),
            ).fetchone()
            return row["data"] if row else None
