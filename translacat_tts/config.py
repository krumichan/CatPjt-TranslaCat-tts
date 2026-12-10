"""合成プロセスに必要な環境設定を起動前に検証する。"""

import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, repr=False)
class ServiceConfig:
    """検証したモデル・音声・受付の設定。資格値は文字列表現へ出さない。"""

    tokens: dict[str, str]
    revision: str
    voices: set[str]
    work_dir: Path
    provider_kind: str
    ffmpeg: str
    wav_rate: int
    max_pending: int
    batch_seconds: int


def read_configuration() -> ServiceConfig:
    """共通の環境値を照合する。モデル、ワーカーやストレージは起動しない。"""
    # 認証と依存の設定値を検証し、開設前に外部合成を呼ばない。
    tokens = {consumer: os.environ["TTS_" + consumer.upper() + "_TOKEN"] for consumer in ("ll", "novel")}
    if len(set(tokens.values())) != 2 or any(not re.fullmatch(r"[!-~]{20,256}", token) for token in tokens.values()):
        raise ValueError("invalid_client_tokens")
    revision = os.environ["TTS_PROFILE_REVISION"]
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", revision):
        raise ValueError("invalid_profile_revision")
    voices = set(os.getenv("TTS_VOICES", "Ono_Anna,Vivian,Ryan").split(","))
    if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", voice) for voice in voices):
        raise ValueError("invalid_voices")
    work_dir = Path(os.environ["TTS_WORK_DIR"]).resolve(strict=True)
    provider_kind = os.environ["TTS_PROVIDER"]
    ffmpeg = os.getenv("TTS_FFMPEG", "ffmpeg")
    wav_rate = int(os.getenv("TTS_LL_WAV_RATE", "24000"))
    max_pending = int(os.getenv("TTS_MAX_PENDING", "2048"))
    batch_seconds = int(os.getenv("TTS_BATCH_SECONDS", "20"))
    if not (8_000 <= wav_rate <= 48_000 and 1 <= max_pending <= 100_000 and 1 <= batch_seconds <= 30):
        raise ValueError("invalid_service_limits")

    return ServiceConfig(tokens, revision, voices, work_dir, provider_kind, ffmpeg, wav_rate,
                         max_pending, batch_seconds)
