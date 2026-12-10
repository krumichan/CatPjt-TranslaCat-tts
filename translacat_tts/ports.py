"""合成ユースケースと SQLite・MySQL・供給元の境界。"""

from typing import Protocol

from .contract import ClaimedJob, JobRequest, ProviderMetrics, WorkWindow


class Provider(Protocol):
    """合成処理の結果として PCM WAV バイト列を返す。"""

    def synthesize(self, job: ClaimedJob, window: WorkWindow, metrics: ProviderMetrics) -> bytes:
        """一つの区間を生成し、利用できる試行メトリクスをその場で記録する。"""

    def close(self) -> None:
        """サービス停止時に所有するプロセスを解放する。"""



class AudioEncoder(Protocol):
    """合成した PCM を要求形式に変換するワーカーの境界。"""

    def encode(self, audio: bytes, output_format: str, speed_milli: int, window: WorkWindow) -> bytes:
        """作業期限と中断を引き継ぎ、保存可能な形式で一区間を返す。"""


class JobStore(Protocol):
    """合成サービス自身が所有する状態・音声・一回分の計測値の保存境界。"""

    def submit(self, consumer: str, key: str, request: JobRequest, accepted_ms: int) -> tuple[str, bool]:
        """利用者範囲の冪等キーを確定し、ジョブ ID と再受付フラグを返す。"""

    def claim(self) -> ClaimedJob | None:
        """期限と優先度に従って一件を原子的に取得し、実行中に進める。"""

    def cancel(self, consumer: str, job_id: str) -> bool:
        """本人の可視ジョブに停止を記録する。"""

    def finish(self, job_id: str, audio: bytes | None, error: str | None, metrics: ProviderMetrics,
               adapter_ms: int | None, encode_ms: int | None) -> None:
        """時限と停止要求を再確認し、結果または失敗と計測値を一緒に確定する。"""

    def status(self, consumer: str, job_id: str) -> dict | None:
        """本人のジョブ状態を返す。"""

    def audio(self, consumer: str, job_id: str) -> bytes | None:
        """本人の確定済みオーディオを返す。"""


class StoreUnavailable(RuntimeError):
    """永続ストアに安全に接続できないか、実行権限を喪失した。"""
