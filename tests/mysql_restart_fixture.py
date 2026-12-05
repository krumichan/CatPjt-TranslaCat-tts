"""同じ実データディレクトリを使う mysqld 停止/再起動の前後を検証する。"""

import hashlib
import json
import sys
from pathlib import Path

from tests.test_contract import VOICE, tone
from tests.test_mysql import fixture_reset
from translacat_tts.contract import JobRequest, ProviderMetrics, now_ms
from translacat_tts.mysql_config import MysqlConfig, Retention, fingerprint_key
from translacat_tts.mysql_store import MysqlStore


def submit(store: MysqlStore, key: str, text: str) -> tuple[str, bool]:
    """固定された合成フィクスチャで30秒の LL 要求を送る。"""
    accepted = now_ms()
    body = {"text": text, "language": "ja", "voice": VOICE, "mode": "listening"}
    return store.submit("ll", key, JobRequest.parse(body, "ll", accepted, {VOICE}), accepted)


def prepare(path: Path) -> None:
    """成功、実行中、待機の三状態を同じ datadir に保存する。"""
    store = MysqlStore(fixture_reset(), "restart-fixture", 500, Retention(), fingerprint_key())
    try:
        success, _ = submit(store, "done-opaque-key", "データベース再起動前の音声です。")
        assert store.claim().job_id == success
        audio = tone()
        store.finish(success, audio, None, ProviderMetrics(), 1, 0)

        active, _ = submit(store, "interrupted-opaque-key", "中断される試行です。")
        assert store.claim().job_id == active
        queued, _ = submit(store, "queued-opaque-key", "再開後に処理されます。")
        result = {"success": success, "active": active, "queued": queued,
                  "audio_sha256": hashlib.sha256(audio).hexdigest()}
        path.write_text(json.dumps(result), encoding="utf-8")
    finally:
        store.close()


def check(path: Path) -> None:
    """実際の DB 再起動後に音声と冪等性を確認し、待機ジョブのみを取得する。"""
    expected = json.loads(path.read_text(encoding="utf-8"))
    store = MysqlStore(MysqlConfig.from_environment(), "restart-fixture", 500, Retention(), fingerprint_key())
    try:
        assert submit(store, "done-opaque-key", "データベース再起動前の音声です。") == (expected["success"], True)
        assert hashlib.sha256(store.audio("ll", expected["success"])).hexdigest() == expected["audio_sha256"]
        assert store.status("ll", expected["active"])["error"] == "worker_interrupted"
        assert store.claim().job_id == expected["queued"]
        print(json.dumps({"mysql_restart": "passed", "success_audio_match": True,
                          "running_replayed": False, "queued_preserved": True, "idempotency_preserved": True}))
    finally:
        store.close()


if __name__ == "__main__":
    {"prepare": prepare, "check": check}[sys.argv[1]](Path(sys.argv[2]))
