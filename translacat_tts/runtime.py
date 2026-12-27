"""内部アプリ用の合成供給元、ジョブストアと単一ワーカーの寿命を管理する。"""

import os
from contextlib import contextmanager
from pathlib import Path

from .app import create_app
from .config import read_configuration
from .ffmpeg_encoder import Encoder
from .native_qwen import QwenProvider
from .providers import RunpodProvider
from .store import Store
from .worker import PlaybackGroups, Worker


@contextmanager
def configured_service():
    """環境設定からアプリと単一ワーカーを構成し、終了時に所有資源を回収する。"""
    config = read_configuration()
    if config.provider_kind == "qwen":
        provider = QwenProvider(Path(os.environ["TTS_QWEN_EXECUTABLE"]), Path(os.environ["TTS_QWEN_MODEL_DIR"]))
    elif config.provider_kind == "runpod":
        provider = RunpodProvider(os.environ["TTS_RUNPOD_URL"], os.environ["TTS_RUNPOD_TOKEN"])
    else:
        raise ValueError("invalid_provider_kind")

    # 出力のプロファイルを固定し、HTTP 終了後にワーカーを停止してから DB を閉じる。
    profile = f"{config.provider_kind}/{config.revision}/pcm{config.wav_rate}-s16le-mono/opus24k-cbr-mono-v1"
    storage = os.getenv("TTS_STORAGE", "sqlite")
    # 専用の消去経路は明示設定時のみ開く。利用できない環境へ暗黙に切り替えない。
    private = os.getenv("TTS_PRIVATE_JOBS", "0")
    if private not in ("0", "1") or (private == "1" and storage != "mysql"):
        raise ValueError("invalid_private_jobs")
    if storage == "mysql":
        from .mysql_config import MysqlConfig, Retention, fingerprint_key
        from .mysql_store import MysqlStore

        store = MysqlStore(MysqlConfig.from_environment(), profile, config.max_pending,
                           Retention.from_environment(), fingerprint_key(), private_jobs=private == "1")
    elif storage == "sqlite":
        store = Store(Path(os.environ["TTS_DB_PATH"]).resolve(), profile, config.max_pending)
    else:
        raise ValueError("invalid_tts_storage")
    # 接続とプロファイルを確定してから処理器を構成する。MySQL モードだけがリース更新と内容消去を有効にする。
    playback = None
    if "novel" in config.tokens and storage == "mysql" and config.provider_kind == "runpod":
        playback = PlaybackGroups(store.submit_playback_batch, store.claim_playback)
    worker = Worker(
        store, provider, Encoder(config.ffmpeg, config.work_dir, config.wav_rate),
        config.batch_seconds, remote_queue=config.provider_kind == "runpod",
        claim_during_encoding=store.claim_during_encoding if playback else None,
        playback=playback, allowed_voices=config.voices,
    )
    try:
        if storage == "mysql":
            app = create_app(config.tokens, config.voices, worker, store.erase_content)
            if private == "1":
                from .api.private_jobs import register_private

                register_private(app, config.tokens, config.voices, store, worker)
            store.start_heartbeat(worker.stop)
        else:
            app = create_app(config.tokens, config.voices, worker)
        # サービスを呼び出し元へ渡す前にワーカーを起動し、最初の合成受付が稼働確認で拒否されないようにする。
        worker.thread.start()
        yield app, worker
    finally:
        # キューを使用するワーカーの終了を待ってからストアを閉じる。完了結果が閉じた接続へ書かれないようにする。
        worker.close()
        store.close()
