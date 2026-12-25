"""合成要求、音声形式、プロバイダー間で共有する型。"""

import io
import threading
import time
import wave
from dataclasses import dataclass


MAX_TEXT = 160
MAX_PLAYBACK_ITEMS = 8
MAX_PLAYBACK_TEXT = 125
MAX_AUDIO_BYTES = 8 * 1024 * 1024
LL_DEADLINE_MS = 45_000
MAX_NOVEL_DEADLINE_MS = 86_400_000
LOW_BUFFER_MS = 10_000
CONTENT_TYPES = {"wav": "audio/wav", "opus": "audio/ogg; codecs=opus"}


@dataclass(frozen=True)
class ConsumerPolicy:
    """認証主体ごとに許す操作・出力と時限を固定する。"""

    output: str
    modes: tuple[str | None, ...]
    max_age_ms: int


# 未登録の主体に小説用の権限を与えない。既存の保存形式名は変更しない。
CONSUMERS = {
    "ll": ConsumerPolicy("wav", (None, "listening"), LL_DEADLINE_MS),
    "novel": ConsumerPolicy("opus", ("batch", "playback"), MAX_NOVEL_DEADLINE_MS),
}
FORMATS = {name: policy.output for name, policy in CONSUMERS.items()}


class RequestError(ValueError):
    """API クライアントに公開できる入力エラー。"""


class ProviderError(Exception):
    """本文や認証情報を含まない、固定コードの処理エラー。"""


class WorkStopped(ProviderError):
    """中断要求か処理時限により生成を停止した。"""


@dataclass(frozen=True)
class ClaimedJob:
    """ストレージがワーカーに引き渡す一件の合成。DB の行形式を公開しない。"""

    job_id: str
    consumer: str
    text: str
    language: str
    voice: str
    speed_milli: int
    priority: int
    deadline_ms: int


@dataclass(frozen=True)
class JobRequest:
    """一回の生成で処理する音声区間と、その優先度・時限。"""

    text: str
    language: str
    voice: str
    speed_milli: int
    priority: int
    deadline_ms: int

    @classmethod
    def parse(cls, body: dict, consumer: str, accepted_ms: int, voices: set[str]) -> "JobRequest":
        """要求を検証し、利用者の種類に応じた優先度と絶対時限を計算する。"""
        # 合成内容の境界を固定して、長いバッチが一回の生成を占有しないようにする。
        allowed = {"text", "language", "voice", "speed", "mode", "buffer_ms", "deadline_ms"}
        if not isinstance(body, dict) or set(body) - allowed:
            raise RequestError("invalid_fields")
        text = body.get("text")
        language = body.get("language")
        voice = body.get("voice")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            raise RequestError("invalid_text")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise RequestError("invalid_text") from None
        if language not in ("ja", "en", "ko"):
            raise RequestError("invalid_language")
        if not isinstance(voice, str) or voice not in voices:
            raise RequestError("invalid_voice")
        speed = body.get("speed", 1)
        if type(speed) not in (int, float) or not 0.5 <= speed <= 2.0:
            raise RequestError("invalid_speed")
        speed_milli = round(1000 * speed)

        # 利用者ごとの優先度を決め、LL の時限には GPU のコールドスタートを含める。
        mode = body.get("mode")
        buffer_ms = body.get("buffer_ms")
        policy = CONSUMERS.get(consumer)
        if policy is None or mode not in policy.modes:
            raise RequestError("invalid_mode")
        if mode == "playback":
            if type(buffer_ms) is not int or not 0 <= buffer_ms <= 3_600_000:
                raise RequestError("invalid_mode")
            priority = int(buffer_ms >= LOW_BUFFER_MS)
        elif "buffer_ms" in body:
            raise RequestError("invalid_mode")
        else:
            priority = 2 if mode == "batch" else 0

        # モードで決めた上限にクライアントの時限を収める。不正値には既定値を代入せず受付エラーを返す。
        max_age = policy.max_age_ms
        deadline_ms = body.get("deadline_ms", accepted_ms + max_age)
        if type(deadline_ms) is not int or deadline_ms <= 0:
            raise RequestError("invalid_deadline")
        return cls(text, language, voice, speed_milli, priority, min(deadline_ms, accepted_ms + max_age))


@dataclass
class ProviderMetrics:
    """試行の観測値。供給元が報告していない項目は None を保持する。"""

    cold_start_ms: int | None = None
    provider_queue_ms: int | None = None
    provider_execution_ms: int | None = None
    provider_cost_usd_micros: int | None = None
    # 同じ実行の課金を重複計上しないため、グループの代表行だけに供給元料金を記録する。
    playback_group_id: str | None = None
    playback_group_size: int | None = None
    engine_ms: int | None = None


@dataclass
class PlaybackMetrics(ProviderMetrics):
    """一括再生だけの内訳。既存の JSON にミリ秒で記録する。"""

    split_ms: int | None = None
    encode_wait_ms: int | None = None
    store_wait_ms: int | None = None


@dataclass(frozen=True)
class WorkWindow:
    """同一試行内で共有する停止条件と単調時計の期限。"""

    deadline: float
    cancelled: threading.Event
    # 原文一括再生の新規受付は、受理済み ID の結果受信より前に締め切る。
    submission_deadline: float | None = None

    def remaining(self) -> float:
        """残り秒を返し、停止条件を満たした時点で固定コードを送出する。"""
        # 明示取消を先に評価し、時限との競合でもワーカーに同じ取消理由を返せるようにする。
        if self.cancelled.is_set():
            raise WorkStopped("cancelled")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise WorkStopped("deadline_exceeded")
        return remaining


def validate_pcm(audio: bytes) -> tuple[int, int, int]:
    """後続合成と形式変換に先立ち、PCM のレート・チャンネル・標本幅を検査して返す。"""
    # デコーダに渡す前に PCM フレーム長と最大生成時間を検証する。
    try:
        with wave.open(io.BytesIO(audio), "rb") as pcm:
            frames, rate = pcm.getnframes(), pcm.getframerate()
            if (
                rate < 8_000
                or rate > 96_000
                or not 0 < frames <= rate * 35
                or not 1 <= pcm.getnchannels() <= 2
                or len(pcm.readframes(frames)) != frames * pcm.getnchannels() * pcm.getsampwidth()
            ):
                raise ProviderError("invalid_provider_wav")

            return rate, pcm.getnchannels(), pcm.getsampwidth()
    except (wave.Error, EOFError) as error:
        raise ProviderError("invalid_provider_wav") from error


def now_ms() -> int:
    """永続化と API で共有する Unix 時刻をミリ秒で返す。"""
    return time.time_ns() // 1_000_000


def elapsed_ms(start: float) -> int:
    """単調時計の開始値から経過ミリ秒を返す。"""
    return round((time.monotonic() - start) * 1_000)
