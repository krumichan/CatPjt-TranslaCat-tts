"""TTS runtime と独立した初期スキーマの適用コマンド。"""

from pathlib import Path

from pymysql.err import ProgrammingError

from .mysql_config import MysqlConfig


SCHEMA_VERSION = 1


def migrate(config: MysqlConfig) -> int:
    """専用 DDL 権限を使い初期マイグレーションを適用する。DDL は再適用可能。"""
    migration = Path(__file__).with_name("mysql_migrations") / "001_tts.sql"
    sql = "\n".join(line for line in migration.read_text(encoding="utf-8").splitlines() if not line.startswith("--"))
    with config.connect(autocommit=True) as connection, connection.cursor() as cursor:
        try:
            cursor.execute("SELECT schema_version FROM tts_queue_guard WHERE id = 1")
            previous = cursor.fetchone()
        except ProgrammingError as error:
            if error.args[0] != 1146:
                raise
            previous = None
        if previous:
            if previous["schema_version"] != SCHEMA_VERSION:
                raise ValueError("unsupported_tts_mysql_schema")
            return SCHEMA_VERSION

        # MySQL/TiDB の DDL は暗黙にコミットされるので、完了マーカーは最後に公開する。
        for statement in sql.split(";"):
            if statement.strip():
                cursor.execute(statement)
        cursor.execute("SELECT schema_version FROM tts_queue_guard WHERE id = 1")
        if cursor.fetchone()["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported_tts_mysql_schema")
    return SCHEMA_VERSION


def main() -> int:
    """対象 DB は環境から読み、資格情報を出力せず適用版のみを返す。"""
    version = migrate(MysqlConfig.from_environment(migration=True))
    print(f"tts_schema_version={version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
