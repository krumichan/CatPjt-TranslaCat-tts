-- 任意機能の専用テーブル。既存の v1 完了マーカーは変更しない。
CREATE TABLE IF NOT EXISTS tts_private_deletions (
    job_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
    operation_key BINARY(32) NOT NULL,
    purge_ms BIGINT UNSIGNED NOT NULL,
    KEY tts_private_retention (purge_ms, job_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
