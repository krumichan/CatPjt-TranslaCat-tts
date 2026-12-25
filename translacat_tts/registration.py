"""内部合成 API の登録範囲と音声設定を、外部接続より先に確定する。"""

import re
from collections.abc import Mapping

from .contract import CONSUMERS


def validate_tokens(tokens: Mapping[str, str]) -> None:
    """空の登録、未知の主体、短いキーと同じ資格の使い回しを拒否する。"""
    if not tokens or not tokens.keys() <= CONSUMERS.keys() or any(
        not isinstance(token, str) or not re.fullmatch(r"[!-~]{20,256}", token)
        for token in tokens.values()
    ) or len(set(tokens.values())) != len(tokens):
        raise ValueError("invalid_client_tokens")


def registered_tokens(env: Mapping[str, str]) -> dict[str, str]:
    """明示時は列挙された主体だけを登録する。未指定時は旧二主体を維持する。"""
    setting = env.get("TTS_CONSUMERS")
    if setting is None:
        names = ["ll", "novel"]
    else:
        names = [name.strip() for name in setting.split(",")]
        if len(names) != len(set(names)) or not set(names) <= CONSUMERS.keys():
            raise ValueError("invalid_tts_consumers")

    # 無効な主体の資格は不要だが、同じ資格が有効な主体として通る構成は拒否する。
    tokens = {name: env.get(f"TTS_{name.upper()}_TOKEN", "") for name in names}
    validate_tokens(tokens)
    for name in CONSUMERS.keys() - tokens.keys():
        if env.get(f"TTS_{name.upper()}_TOKEN") in tokens.values():
            raise ValueError("invalid_client_tokens")
    return tokens


def shared_voices(env: Mapping[str, str], names: frozenset[str]) -> dict[str, set[str]]:
    """共有モデルの許可音声を主体別に制限する。指定のない主体だけ旧一覧を参照する。"""
    result = {}
    for name in names:
        raw = env.get(f"TTS_{name.upper()}_VOICES", env.get("TTS_VOICES", "Ono_Anna,Vivian,Ryan"))
        voices = set(raw.split(","))
        if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", voice) for voice in voices):
            raise ValueError("invalid_voices")
        result[name] = voices
    return result


def wav_sample_rate(env: Mapping[str, str]) -> int:
    """出力とキャッシュ版に同じ値を使う。旧 LL 設定は登録一覧を省略したときだけ引き継ぐ。"""
    # 新設定が空や不正なら起動を拒否する。明示登録時は無効な旧設定を参照しない。
    value = env.get("TTS_WAV_RATE")
    if value is None and "TTS_CONSUMERS" not in env:
        value = env.get("TTS_LL_WAV_RATE")
    try:
        rate = 24_000 if value is None else int(value)
    except ValueError:
        raise ValueError("invalid_service_limits") from None
    if not 8_000 <= rate <= 48_000:
        raise ValueError("invalid_service_limits")
    return rate
