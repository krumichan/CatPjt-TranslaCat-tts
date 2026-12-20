"""日本語小説を一度だけ合成し、音声と中止の単位を文ごとに保つ結合検査。"""

import base64
import io
import os
import tempfile
import threading
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from tests import test_contract as contract
from tests.test_mysql import MYSQL_ENABLED, fixture_reset
from translacat_tts.contract import JobRequest, ProviderError, ProviderMetrics, RequestError, now_ms
from translacat_tts.mysql_config import Retention, fingerprint_key
from translacat_tts.mysql_store import MysqlStore
from translacat_tts.service import JOBS, configured_service


# 短い発声と無音を連結し、境界の前後で長さが異なるテスト用の PCM を作る。
def _utterance() -> bytes:
    with wave.open(io.BytesIO(contract.tone())) as sample:
        tone = sample.readframes(sample.getnframes())
    target = io.BytesIO()
    with wave.open(target, "wb") as output:
        output.setparams((1, 2, 24_000, 0, "NONE", ""))
        output.writeframes(tone * 3 + bytes(24_000) + tone * 5)
    return target.getvalue()


# 受付順・本文・冪等キーを分け、同一音声の再利用と別文脈での再合成を区別する。
def _body(prefix="unit", texts=("猫が鳴いた。", "窓の向こうで犬が吠えた。")):
    return {"items": [
        {"text": text, "key": f"{prefix}:{index}", "voice": contract.VOICE, "language": "ja",
         "speed": 1, "mode": "playback", "buffer_ms": 0}
        for index, text in enumerate(texts)
    ]}


@unittest.skipUnless(MYSQL_ENABLED, "isolated MySQL fixture not configured")
class PlaybackGroupsTest(unittest.TestCase):
    """本物の FastAPI・MySQL・FFmpeg と隔離した Runpod 応答を使用する。"""

    def setUp(self):
        """テストの所有するスキーマと一時ディレクトリで本番の構成経路を使う。"""
        fixture_reset()
        root = self.enterContext(tempfile.TemporaryDirectory(dir=os.getenv("TTS_TEST_ROOT")))
        self.mock = ThreadingHTTPServer(("127.0.0.1", 0), contract.RunpodMock)
        self.mock.release = threading.Event()
        self.mock.calls, self.mock.cancels = [], []
        self.mock.wav_b64 = base64.b64encode(_utterance()).decode("ascii")
        port = self.enterContext(contract.serving(self.mock))

        # 先に試験用の供給元を起動し、環境の外部エンドポイントは一切使用しない。
        self.enterContext(patch.dict(os.environ, {
            "TTS_LL_TOKEN": contract.TOKENS["ll"], "TTS_NOVEL_TOKEN": contract.TOKENS["novel"],
            "TTS_PROFILE_REVISION": "groups", "TTS_WORK_DIR": root, "TTS_STORAGE": "mysql",
            "TTS_PROVIDER": "runpod", "TTS_RUNPOD_URL": f"http://127.0.0.1:{port}",
            "TTS_RUNPOD_TOKEN": "isolated-runpod-token", "TTS_VOICES": contract.VOICE + ",Vivian",
        }))
        app, self.worker = self.enterContext(configured_service())
        self.port = self.enterContext(contract.serving_api(app))

    # 複数文の受付を試み、状態コードと公開された文ごとの ID を読み取る。
    def _offer(self, body, code=202):
        status, _, response = contract.request(self.port, "POST", JOBS + "/batch", "novel", body)
        self.assertEqual(status, code, response)
        return response.get("items", [])

    # 成功だけを待たず、失敗時にも端末状態を返す。
    def _terminal(self, item):
        def lookup():
            """状態照会を繰り返しても合成は増えない。"""
            response = contract.request(self.port, "GET", JOBS + "/" + item["job_id"], "novel")[2]
            return response if response["state"] in contract.TERMINAL else None

        return contract.await_condition(lookup)

    def test_one_run_two_seekable_files_receipts_and_context(self):
        """二つの異なる Opus が一回の合成から得られ、キャッシュは組と文脈を区別する。"""
        body = _body()
        first = self._offer(body)
        self.assertEqual([item["key"] for item in first], ["unit:0", "unit:1"])
        replay = self._offer(body, 200)
        self.assertEqual([row["job_id"] for row in first], [row["job_id"] for row in replay])
        rows = [self._terminal(item) for item in first]
        self.assertEqual([row["state"] for row in rows], ["succeeded", "succeeded"], rows)
        self.assertEqual(len(self.mock.calls), 1)
        self.assertEqual(self.mock.calls[0]["input"]["text"], "猫が鳴いた。\n窓の向こうで犬が吠えた。")
        self.assertEqual([row["metrics"]["playback_group_size"] for row in rows], [2, 2])
        self.assertEqual({row["metrics"]["playback_group_id"] for row in rows}, {rows[0]["job_id"]})
        self.assertEqual(sum(row["metrics"]["provider_cost_usd_micros"] for row in rows), 4)

        # 片方だけの取得、先の文への移動、元の文への再移動でも同じ Opus に戻る。
        def download(item):
            """各文の音声は本人のみに返す。"""
            url = JOBS + "/" + item["job_id"] + "/audio"
            self.assertEqual(contract.request(self.port, "GET", url, "ll")[0], 404)
            code, _, audio = contract.request(self.port, "GET", url, "novel")
            self.assertEqual(code, 200)
            self.assertTrue(audio.startswith(b"OggS"))
            return audio

        one, two = [download(item) for item in first]
        self.assertLess(len(one), len(two))
        self.assertEqual(download(first[0]), one)
        aliases = self._offer(_body("alias"))
        self.assertTrue(all(item["cache_hit"] for item in aliases))
        self.assertEqual([download(item) for item in aliases], [one, two])
        self.assertEqual(len(self.mock.calls), 1)

        # 同じ先頭文でも後続が変わった組と単独依頼には他の文脈の音声を流用しない。
        changed = _body("another", ("猫が鳴いた。", "窓の向こうで鳥が鳴いた。"))
        next_rows = [self._terminal(item) for item in self._offer(changed)]
        self.assertEqual([row["state"] for row in next_rows], ["succeeded", "succeeded"])
        self.assertFalse(any(row["cache_hit"] for row in next_rows))
        single = {k: v for k, v in body["items"][0].items() if k != "key"}
        self.assertEqual(contract.request(self.port, "POST", JOBS, "novel", single, "unit:0")[0], 409)
        standalone = contract.request(self.port, "POST", JOBS, "novel", single, "single")[2]
        self.assertFalse(self._terminal(standalone)["cache_hit"])
        self.assertEqual(len(self.mock.calls), 3)

    def test_reject_before_dispatch(self):
        """LL・別言語・過大入力・単独・重複キーの混入を合成前に拒否する。"""
        for consumer, expected in ((None, 401), ("ll", 403)):
            response = contract.request(self.port, "POST", JOBS + "/batch", consumer, _body())
            self.assertEqual(response[0], expected)
        for fields in ({"language": "ko"}, {"voice": "Vivian"}, {"speed": 1.1},
                       {"mode": "batch"}, {"key": "unit:0"}, {"key": "unsafe key"}):
            data = _body()
            data["items"][-1].update(fields)
            self._offer(data, 400)

        # 改行一文字も含め、総入力を上限以下にする。
        for texts in ([], ["一"], ["文"] * 9, ["あ" * 122, "いいい"]):
            self._offer(_body(texts=texts), 400)
        self.assertEqual(self.mock.calls, [])

    def test_cancel_sibling_preserves_other_and_overlaps_next(self):
        """個々の停止は、同時に変換中の他の文や次の合成を停止しない。"""
        entered = threading.Event()
        release = threading.Event()
        original = self.worker._encoder.encode

        def wait(raw, output_format, speed, window):
            """確定前に認可済み取消と次の合成を挿入する。"""
            entered.set()
            while not release.wait(0.01):
                window.remaining()
            return original(raw, output_format, speed, window)

        with patch.object(self.worker._encoder, "encode", side_effect=wait):
            try:
                first = self._offer(_body())
                self.assertTrue(entered.wait(5))
                self.assertTrue(all(self.worker.provider_ready(item["job_id"]) for item in first))
                second = self._offer(_body("second", ("朝を迎えた。", "足元に小さな花が咲いた。")))
                contract.await_condition(lambda: len(self.mock.calls) == 2)
                url = JOBS + "/" + first[0]["job_id"]
                self.assertEqual(contract.request(self.port, "GET", url + "/audio", "novel")[0], 409)
                self.assertEqual(contract.request(self.port, "DELETE", url, "novel")[0], 200)
            finally:
                release.set()

            states = [self._terminal(item)["state"] for item in first + second]
            self.assertEqual(states, ["cancelled", "succeeded", "succeeded", "succeeded"])
            self.assertEqual(len(self.mock.calls), 2)

    def test_alignment_failure_is_terminal_without_resubmission(self):
        """境界の誤判定を成功扱いせず、再照会でも有料の再合成を起こさない。"""
        with patch("translacat_tts.worker.split_sentences",
                   side_effect=ProviderError("invalid_sentence_alignment")):
            first = self._offer(_body())
            rows = [self._terminal(item) for item in first]
            self.assertEqual({row["state"] for row in rows}, {"failed"})
            self.assertEqual({row["error"] for row in rows}, {"invalid_sentence_alignment"})
            self._offer(_body(), 200)
            self.assertEqual(len(self.mock.calls), 1)

    def test_concurrent_group_replay_calls_provider_once(self):
        """二つの同時受付が同じ文 ID を返し、供給元呼び出しは一回にまとまる。"""
        barrier = threading.Barrier(2)

        def submit(_):
            """二つの要求を同時に解放する。"""
            barrier.wait(timeout=5)
            return contract.request(self.port, "POST", JOBS + "/batch", "novel", _body())

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, range(2)))
        self.assertEqual(sorted(row[0] for row in results), [200, 202])
        first, second = [row[2]["items"] for row in results]
        self.assertEqual([row["job_id"] for row in first], [row["job_id"] for row in second])
        self.assertEqual([self._terminal(item)["state"] for item in first], ["succeeded"] * 2)
        self.assertEqual(len(self.mock.calls), 1)


@unittest.skipUnless(MYSQL_ENABLED, "isolated MySQL fixture not configured")
class GroupClaimTest(unittest.TestCase):
    """キューの境界・取消前後・再起動時の取得を供給元に接続せず検査する。"""

    def test_capacity_rollback_and_contiguous_claim_after_restart(self):
        """途中の一件が拒否されたら全体を戻し、取消後は空白を跨いだ連結を行わない。"""
        config = fixture_reset()
        profile = "runpod/fixture-v1"
        key = fingerprint_key()
        accepted = now_ms()
        commands = [
            (str(index), JobRequest(str(index), "ja", contract.VOICE, 1000, 0, accepted + 30_000))
            for index in range(4)
        ]
        limited = MysqlStore(config, profile, 3, Retention(), key)
        try:
            with self.assertRaisesRegex(RequestError, "queue_full"):
                limited.submit_playback_batch(commands, accepted)
            self.assertIsNone(limited.claim())
        finally:
            limited.close()

        # 三文目を取り消し、再起動後も前二文と四文目を別合成として取得する。
        pending = MysqlStore(config, profile, 8, Retention(), key)
        try:
            rows, _ = pending.submit_playback_batch(commands, accepted)
            self.assertTrue(pending.cancel("novel", rows[2]["job_id"]))
        finally:
            pending.close()
        resumed = MysqlStore(config, profile, 8, Retention(), key)
        self.addCleanup(resumed.close)
        first = resumed.claim_playback(())
        self.assertEqual([job.text for job in first], ["0", "1"])
        for job in first:
            resumed.finish(job.job_id, b"partial", None, ProviderMetrics(), 1, 1)
        rest = resumed.claim_playback(())
        self.assertEqual([job.text for job in rest], ["3"])
        resumed.finish(rest[0].job_id, b"partial", None, ProviderMetrics(), 1, 1)

        # 不完全な文脈の成果物が、次の一括受付で完全な組のキャッシュにならない。
        next_commands = [("new" + name, item) for name, item in commands]
        rows, _ = resumed.submit_playback_batch(next_commands, now_ms())
        self.assertFalse(any(row["cache_hit"] for row in rows))
        self.assertEqual([job.text for job in resumed.claim_playback(())], ["0", "1", "2", "3"])
