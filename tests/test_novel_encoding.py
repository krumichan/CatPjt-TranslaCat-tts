"""単一の合成と先行エンコードの中断、公開、異常終了を同期点で検査する。"""

import threading
import unittest
from unittest.mock import Mock

from tests.test_contract import await_condition, tone
from translacat_tts.contract import ClaimedJob, ProviderError, now_ms
from translacat_tts.jobs import SynthesisJobs
from translacat_tts.ports import StoreUnavailable
from translacat_tts.worker import Worker


class NovelEncodingTest(unittest.TestCase):
    """二つのステージを個別に止めて公開前の状態と単一実行を検査する。"""

    def setUp(self):
        """最初の変換と次の合成だけが同時に待機できるキューを用意する。"""
        self.first = ClaimedJob("a", "novel", "最初", "ja", "voice", 1000, 0, now_ms() + 30_000)
        self.second = ClaimedJob("b", "novel", "次", "ja", "voice", 1000, 1, now_ms() + 30_000)
        self.store = Mock()
        pending = [self.first]
        self.store.claim.side_effect = lambda: pending.pop() if pending else None
        # DB の一回限りの取得を再現し、変換完了通知ごとに同じ行を渡さない。
        following = [self.second]
        self.store.claim_during_encoding.side_effect = lambda _: following.pop() if following else None
        self.store.status.side_effect = lambda *_: {"state": "running", "cancel_requested": False}
        self.provider, self.encoder = Mock(), Mock()
        self.provider.synthesize.side_effect = self._synthesize
        self.encoder.encode.side_effect = self._encode
        self.entered = threading.Event()
        self.next_entered = threading.Event()
        self.release = threading.Event()
        self.next_release = threading.Event()

        self.worker = Worker(
            self.store, self.provider, self.encoder, 20, remote_queue=True,
            claim_during_encoding=self.store.claim_during_encoding,
        )
        self.jobs = SynthesisJobs(self.worker, None)
        self.addCleanup(self.worker.close)

    # 一件目だけ即座に成功し、二件目は停止または明示解放を待つ。
    def _synthesize(self, job, window, _metrics):
        if job == self.second:
            self.next_entered.set()
            self._wait(self.next_release, window)
        return tone()

    # PCM の受領後、保存前に停止操作を差し込む。
    def _encode(self, _raw, _format, _speed, window):
        self.entered.set()
        self._wait(self.release, window)
        return b"encoded"

    # 試験失敗時にも中断信号を優先して終了する。
    @staticmethod
    def _wait(release, window):
        while not release.wait(0.01):
            window.remaining()

    # 変換を保持したまま次の供給元呼出しを待つ。
    def _overlap(self):
        self.worker.thread.start()
        self.assertTrue(self.entered.wait(2))
        self.assertTrue(self.jobs.status("novel", "a")["provider_ready"])
        self.assertNotIn("provider_ready", self.jobs.status("ll", "a"))
        self.worker.notify()
        self.assertTrue(self.next_entered.wait(2))
        self.assertNotIn("provider_ready", self.jobs.status("novel", "b"))
        self.store.claim_during_encoding.assert_called_once_with("a")
        self.store.finish.assert_not_called()

    def test_stop_interrupts_both_stages_and_prevents_another_claim(self):
        """停止指示後は変換と合成の両方を回収して、未発行の要求を取り出さない。"""
        self._overlap()
        self.worker.stop()
        self.worker.thread.join(2)

        self.assertFalse(self.worker.thread.is_alive())
        self.assertFalse(self.worker.provider_ready("a"))
        self.assertCountEqual(
            [call.args[:3] for call in self.store.finish.call_args_list],
            [("a", None, "worker_interrupted"), ("b", None, "worker_interrupted")],
        )
        self.assertEqual(self.provider.synthesize.call_count, 2)

    def test_cancel_encoder_only_and_finish_second_once(self):
        """異なる要求の中断信号を混同せず、次の要求だけを正常に保存する。"""
        self._overlap()
        self.jobs.cancel("novel", "a")
        self.assertFalse(self.worker.provider_ready("a"))
        self.next_release.set()
        self.release.set()
        await_condition(lambda: self.store.finish.call_count == 2)

        self.assertEqual(self.provider.synthesize.call_count, 2)
        self.assertEqual(
            [call.args[:3] for call in self.store.finish.call_args_list],
            [("a", None, "cancelled"), ("b", b"encoded", None)],
        )

    def test_lost_lease_stops_provider_without_replaying_the_write(self):
        """変換完了時の保存障害でも、同じ結果を再送せずに親を停止する。"""
        def fail_first(job_id, *_):
            if job_id == "a":
                raise StoreUnavailable("unavailable")

        self.store.finish.side_effect = fail_first
        self._overlap()
        self.release.set()
        self.worker.thread.join(2)

        self.assertFalse(self.worker.thread.is_alive())
        self.assertEqual([call.args[0] for call in self.store.finish.call_args_list], ["a", "b"])
        self.assertEqual(self.store.finish.call_args.args[1:3], (None, "worker_interrupted"))
        self.assertEqual(self.provider.synthesize.call_count, 2)

    def test_invalid_pcm_never_unlocks_a_successor(self):
        """壊れた応答は変換中にも次候補の受付中にも見せない。"""
        self.provider.synthesize.side_effect = None
        self.provider.synthesize.return_value = b"corrupted"
        self.worker.thread.start()
        await_condition(lambda: self.store.finish.called)

        self.store.claim_during_encoding.assert_not_called()
        self.encoder.encode.assert_not_called()
        self.assertFalse(self.worker.provider_ready("a"))
        self.assertEqual(self.store.finish.call_args.args[1:3], (None, "invalid_provider_wav"))

    def test_encoder_error_revokes_readiness_before_persisting(self):
        """確定前でも変換失敗を検知した時点で、次候補の受付を閉じる。"""
        self.encoder.encode.side_effect = ProviderError("encoding_failed")
        observed = []
        self.store.finish.side_effect = lambda *_: observed.append(self.worker.provider_ready("a"))
        self.worker.thread.start()
        await_condition(lambda: bool(observed))

        self.assertEqual(observed, [False])
        self.assertEqual(self.store.finish.call_args.args[1:3], (None, "encoding_failed"))
        self.store.claim_during_encoding.assert_not_called()
