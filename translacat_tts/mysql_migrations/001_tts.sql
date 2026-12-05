-- TTS 専用 DB に適用する。最後のガード行を runtime の移行完了マーカーにする。
CREATE TABLE IF NOT EXISTS tts_jobs (
    job_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
    consumer VARCHAR(8) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    request_key VARBINARY(32) NOT NULL,
    request_fingerprint VARBINARY(32) NOT NULL,
    cache_key VARBINARY(32) NOT NULL,
    profile VARCHAR(255) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    synthesis_text VARCHAR(160) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin,
    language VARCHAR(2) CHARACTER SET ascii NOT NULL,
    voice VARCHAR(40) CHARACTER SET ascii NOT NULL,
    speed_milli SMALLINT UNSIGNED NOT NULL,
    priority TINYINT UNSIGNED NOT NULL,
    sequence_no BIGINT UNSIGNED NOT NULL,
    deadline_ms BIGINT UNSIGNED NOT NULL,
    input_expiry_ms BIGINT UNSIGNED NOT NULL,
    state VARCHAR(10) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    created_ms BIGINT UNSIGNED NOT NULL,
    started_ms BIGINT UNSIGNED,
    finished_ms BIGINT UNSIGNED,
    purge_ms BIGINT UNSIGNED,
    artifact_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin,
    cache_hit TINYINT UNSIGNED NOT NULL DEFAULT 0,
    error VARCHAR(64) CHARACTER SET ascii,
    adapter_ms INT UNSIGNED,
    encode_ms INT UNSIGNED,
    provider_metrics VARCHAR(1024) CHARACTER SET ascii,
    cancel_requested TINYINT UNSIGNED NOT NULL DEFAULT 0,
    UNIQUE KEY tts_request (consumer, request_key),
    KEY tts_queue_order (state, priority, deadline_ms, created_ms, sequence_no),
    KEY tts_queue_deadline (state, deadline_ms),
    KEY tts_job_retention (purge_ms, job_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS tts_audio (
    artifact_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
    cache_key VARBINARY(32) NOT NULL,
    expires_ms BIGINT UNSIGNED NOT NULL,
    byte_count INT UNSIGNED NOT NULL,
    UNIQUE KEY tts_audio_cache (cache_key),
    KEY tts_audio_retention (expires_ms, artifact_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS tts_audio_segments (
    artifact_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    part SMALLINT UNSIGNED NOT NULL,
    data MEDIUMBLOB NOT NULL,
    PRIMARY KEY (artifact_id, part)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS tts_queue_guard (
    id TINYINT UNSIGNED PRIMARY KEY,
    schema_version INT UNSIGNED NOT NULL,
    key_id VARBINARY(32),
    owner_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin,
    lease_ms BIGINT UNSIGNED NOT NULL DEFAULT 0,
    sequence_no BIGINT UNSIGNED NOT NULL DEFAULT 0
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

INSERT INTO tts_queue_guard (id, schema_version) VALUES (1, 1)
ON DUPLICATE KEY UPDATE id = 1;
