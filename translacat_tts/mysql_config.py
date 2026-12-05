"""TTS 専用 MySQL/TiDB 接続と保管期間をプロセス環境から構成する。"""

import os
import re
import ssl
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Retention:
    """受付時の入力上限と、完了時からの音声・メタデータの保管期間（秒）。"""

    input_seconds: int = 86_400
    audio_seconds: int = 86_400
    job_seconds: int = 604_800
    sweep_seconds: int = 15

    def __post_init__(self) -> None:
        """期限を有限に保ち、音声より早く結果メタデータが失効する設定を拒む。"""
        if not (1 <= self.input_seconds <= 31_536_000 and
                1 <= self.audio_seconds <= self.job_seconds <= 31_536_000 and
                1 <= self.sweep_seconds <= 300):
            raise ValueError("invalid_tts_retention")

    @classmethod
    def from_environment(cls) -> "Retention":
        """各 TTL を秒で読み、未設定には既定値を使う。"""
        return cls(
            int(os.getenv("TTS_INPUT_TTL_SECONDS", "86400")),
            int(os.getenv("TTS_AUDIO_TTL_SECONDS", "86400")),
            int(os.getenv("TTS_JOB_TTL_SECONDS", "604800")),
            int(os.getenv("TTS_SWEEP_SECONDS", "15")),
        )


@dataclass(frozen=True)
class MysqlConfig:
    """DB 接続の資格情報とトランスポート。パスワードは repr に含めない。"""

    database: str
    user: str
    password: str = field(repr=False)
    socket: str | None = None
    host: str | None = None
    port: int = 3306
    ca: str | None = None

    @classmethod
    def from_environment(cls, *, migration: bool = False) -> "MysqlConfig":
        """runtime と migration のアカウントを別々に読み、TTS 専用 DB に限定する。"""
        database = os.environ["TTS_DB_NAME"]
        prefix = "TTS_DB_MIGRATION_" if migration else "TTS_DB_"
        user, password = os.environ[prefix + "USER"], os.environ[prefix + "PASSWORD"]
        socket, host, ca = (os.getenv("TTS_DB_" + suffix) for suffix in ("SOCKET", "HOST", "TLS_CA"))
        port = int(os.getenv("TTS_DB_PORT", "3306"))
        if not re.fullmatch(r"translacat_tts(?:_[a-z0-9_]+)?", database) or len(database) > 64:
            raise ValueError("expected_tts_database")
        if not user or not password or not 1 <= port <= 65535 or bool(socket) == bool(host) or (host and not ca):
            raise ValueError("invalid_tts_database_connection")
        return cls(database, user, password, socket, host, port, ca)

    def connect(self, *, autocommit: bool = False):
        """ローカルソケットか CA・ホスト名検証つき TLS で MySQL プロトコルに接続する。"""
        import pymysql

        transport = {"unix_socket": self.socket, "ssl_disabled": True} if self.socket else {
            "host": self.host, "port": self.port, "ssl": ssl.create_default_context(cafile=self.ca),
        }
        return pymysql.connect(
            **transport, database=self.database, user=self.user, password=self.password,
            charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor, binary_prefix=True,
            connect_timeout=4, read_timeout=5, write_timeout=5, autocommit=autocommit,
        )


def fingerprint_key() -> bytes:
    """独立した32バイト HMAC キーを固定し、再試行キーと原文の指紋に使用する。"""
    value = os.environ["TTS_FINGERPRINT_KEY_HEX"]
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("invalid_tts_fingerprint_key")
    return bytes.fromhex(value)
