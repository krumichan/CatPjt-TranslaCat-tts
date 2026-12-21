"""HTTP から独立した、受付・照会・取消・内容消去の操作。"""

from collections.abc import Callable

from .contract import JobRequest, now_ms
from .worker import Worker


class SynthesisJobs:
    """利用者単位のストア操作と、確定後のワーカー通知をまとめる。"""

    def __init__(self, worker: Worker, erase_content: Callable[[str, str], bool] | None):
        """ワーカーと、対応するストアだけが提供する内容消去を受け取る。"""
        self._worker = worker
        self._erase_content = erase_content

    @property
    def can_erase(self) -> bool:
        return self._erase_content is not None

    def available(self) -> bool:
        """合成を起こさず、受付に必要な常駐ワーカーの状態を確かめる。"""
        return self._worker.thread.is_alive()

    def submit(self, consumer: str, key: str, command: JobRequest, accepted_ms: int) -> tuple[dict | None, bool]:
        """冪等な受付を永続化し、通知後の可視状態と再受付フラグを返す。"""
        store = self._worker.store
        job_id, duplicate = store.submit(consumer, key, command, accepted_ms)

        # 受付が確定してから通知し、未確定のジョブを実行側に見せない。
        self._worker.notify()
        return store.status(consumer, job_id), duplicate

    @property
    def can_group_playback(self) -> bool:
        return self._worker.playback is not None

    def submit_playback_batch(
        self, commands: list[tuple[str, JobRequest]], accepted_ms: int,
    ) -> tuple[list[dict], bool]:
        """一括受付の確定後だけ派送を起こし、要求順にキーと文ごとの状態を返す。"""
        playback = self._worker.playback
        if playback is None:
            raise RuntimeError("playback_batch_unavailable")
        items, duplicate = playback.submit(commands, accepted_ms)
        self._worker.notify()
        return items, duplicate

    def cancel(self, consumer: str, job_id: str) -> None:
        """本人の取消しが確定した場合だけ実行中の試行へ停止を伝える。"""
        if self._worker.store.cancel(consumer, job_id):
            self._worker.cancel_active(job_id)

    def erase(self, consumer: str, job_id: str) -> bool:
        """対応ストアで本人の内容を削除し、削除後に実行中の試行へ停止を伝える。"""
        if self._erase_content is None or not self._erase_content(consumer, job_id):
            return False

        self._worker.cancel_active(job_id)
        return True

    def status(self, consumer: str, job_id: str) -> dict | None:
        """本人から見える現在状態を返し、範囲外のジョブは公開しない。"""
        state = self._worker.store.status(consumer, job_id)

        # 確定前の音声は配信しない。本人の実行中ジョブに限り次の一区間の受付目安を伝える。
        if (state and consumer == "novel" and state["state"] == "running"
                and not state["cancel_requested"] and self._worker.provider_ready(job_id)):
            state["provider_ready"] = True
        return state

    def playback_status(self, job_id: str, committing: bool) -> dict | None:
        """小説の先頭だけを最長 1.5 秒待ち、通知後も本人の DB 状態を読み直す。"""
        with self._worker.watch_delivery(job_id) as event:
            state = self.status("novel", job_id)
            if (not state or event is None or state["state"] not in ("running", "queued")
                    or state["cancel_requested"] or (state.get("provider_ready") and not committing)):
                return state

            # 既存の締切を更新しない。通知のない旧ワーカーでも通常の再照会に復帰する。
            remaining = (state["deadline_ms"] - now_ms()) / 1000
            if remaining > 0:
                event.wait(min(1.5, remaining))
                return self.status("novel", job_id)
            return state

    def audio(self, consumer: str, job_id: str) -> bytes | None:
        """本人の確定済み音声だけをストアから取得する。"""
        return self._worker.store.audio(consumer, job_id)
