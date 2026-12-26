"""合成プロセスに必要な環境設定を起動前に検証する。"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from .contract import CONSUMERS
from .registration import registered_tokens, shared_voices, wav_sample_rate


@dataclass(frozen=True, repr=False)
class ServiceConfig:
    """検証したモデル・音声・受付の設定。資格値は文字列表現へ出さない。"""

    tokens: dict[str, str]
    revision: str
    voices: dict[str, set[str]]
    work_dir: Path
    provider_kind: str
    ffmpeg: str
    wav_rate: int
    max_pending: int
    batch_seconds: int


def read_configuration() -> ServiceConfig:
    """共通の環境値を照合する。モデル、ワーカーやストレージは起動しない。"""
    # 認証と依存の設定値を検証し、開設前に外部合成を呼ばない。
    tokens = registered_tokens(os.environ)
    voices = shared_voices(os.environ, frozenset(tokens))

    # 実際の出力設定とキャッシュの版を同じ値に固定する。
    revision = os.environ["TTS_PROFILE_REVISION"]
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", revision):
        raise ValueError("invalid_profile_revision")
    work_dir = Path(os.environ["TTS_WORK_DIR"]).resolve(strict=True)
    provider_kind = os.environ["TTS_PROVIDER"]
    ffmpeg = os.getenv("TTS_FFMPEG", "ffmpeg")
    wav_rate = wav_sample_rate(os.environ)
    max_pending = int(os.getenv("TTS_MAX_PENDING", "2048"))

    # 一括合成を受け付ける主体がない場合、撤去済みの設定で対話型の起動を止めない。
    accepts_batch = any("batch" in CONSUMERS[name].modes for name in tokens)
    batch_seconds = int(os.getenv("TTS_BATCH_SECONDS", "20")) if accepts_batch else 20
    if not (1 <= max_pending <= 100_000 and 1 <= batch_seconds <= 30):
        raise ValueError("invalid_service_limits")

    return ServiceConfig(tokens, revision, voices, work_dir, provider_kind, ffmpeg, wav_rate,
                         max_pending, batch_seconds)
