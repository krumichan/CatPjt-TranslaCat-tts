"""有料の供給元を呼ばず、登録された主体の内部 HTTP 契約を検査する。"""

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tests import test_contract as contract
from translacat_tts.config import read_configuration
from translacat_tts.contract import (
    ClaimedJob, JobRequest, ProviderError, ProviderMetrics, RequestError, WorkWindow,
)
from translacat_tts.worker import Worker
from translacat_tts.registration import registered_tokens, shared_voices, wav_sample_rate
from translacat_tts.service import JOBS, configured_service, create_app


FIXTURE_TOKEN = "mock-another-user-fixture-token"
BODY = {"text": "例文です。", "language": "ja", "voice": contract.VOICE}


class RegistrationTest(unittest.TestCase):
    """認証とキャッシュ互換性を検証し、未登録の供給元に到達しないことを確認する。"""

    def test_invalid_registration_never_opens_a_client(self):
        """空・重複・未知の主体や共用キーを許可しない。"""
        env = {"TTS_LL_TOKEN": contract.TOKENS["ll"], "TTS_TOKEN": contract.TOKENS["novel"]}
        for value in ("", " ", "ll,", "ll,ll", "ll,other", "listen", "*", "novel", "LL"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                registered_tokens(dict(env, TTS_CONSUMERS=value))

        # 無効なトークンの流用と直接注入での検証抜けも拒否する。
        with self.assertRaises(ValueError):
            registered_tokens(dict(env, TTS_CONSUMERS="ll", TTS_NOVEL_TOKEN=env["TTS_LL_TOKEN"]))
        for tokens in ({}, {"other": FIXTURE_TOKEN}, {"ll": "short"}, {"ll": FIXTURE_TOKEN, "novel": FIXTURE_TOKEN}):
            with self.assertRaises(ValueError):
                create_app(tokens, set(), Mock())
        with self.assertRaises(RequestError):
            JobRequest.parse(dict(BODY, mode="batch"), "other", 1, {contract.VOICE})

    def test_voice_allowlists_and_priorities(self):
        """登録別の音声制限と、LL の期限・低バッファの優先度を保つ。"""
        env = {"TTS_LL_VOICES": "ll_voice", "TTS_NOVEL_VOICES": "novel_voice"}
        voices = shared_voices(env, frozenset({"ll", "novel"}))
        with self.assertRaises(RequestError):
            JobRequest.parse(dict(BODY, voice="novel_voice"), "ll", 1, voices["ll"])

        ll = JobRequest.parse(dict(BODY, voice="ll_voice"), "ll", 1, voices["ll"])
        novel = JobRequest.parse(dict(BODY, voice="novel_voice", mode="playback", buffer_ms=0),
                                 "novel", 1, voices["novel"])
        self.assertEqual((ll.priority, ll.deadline_ms, novel.priority), (0, 45001, 0))

    def test_common_rate_and_legacy_cache(self):
        """旧設定から明示登録に移行しても同一出力設定なら保存済み音声を再利用する。"""
        for invalid in ("", "broken", "7999", "48001"):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                wav_sample_rate({"TTS_WAV_RATE": invalid, "TTS_LL_WAV_RATE": "24000"})
        self.assertEqual(wav_sample_rate({"TTS_CONSUMERS": "ll", "TTS_LL_WAV_RATE": "44100"}), 24000)
        self.assertEqual(wav_sample_rate({"TTS_WAV_RATE": "32000", "TTS_LL_WAV_RATE": "broken"}), 32000)

        # 同じ DB を順に開き、別の受付キーでも再実行なしで同じプロファイルに命中させる。
        with tempfile.TemporaryDirectory() as root, patch("translacat_tts.runtime.RunpodProvider") as shared, \
                patch("translacat_tts.ffmpeg_encoder.Encoder.encode", return_value=b"ready"):
            legacy = {
                "TTS_WORK_DIR": root, "TTS_DB_PATH": str(Path(root) / "jobs.db"),
                "TTS_LL_TOKEN": contract.TOKENS["ll"], "TTS_NOVEL_TOKEN": contract.TOKENS["novel"],
                "TTS_PROVIDER": "runpod", "TTS_PROFILE_REVISION": "fixture-v1",
                "TTS_RUNPOD_URL": "http://127.0.0.1:1", "TTS_RUNPOD_TOKEN": "isolated-runpod-token",
                "TTS_LL_WAV_RATE": "32000",
            }
            explicit = dict(legacy, TTS_CONSUMERS="ll", TTS_WAV_RATE="32000", TTS_LL_WAV_RATE="broken")
            shared.return_value.synthesize.return_value = b"raw"
            for key, env in (("before", legacy), ("after", explicit)):
                with patch.dict(os.environ, env, clear=True), configured_service() as (app, worker), \
                        contract.serving_api(app) as port:
                    code, _, result = contract.request(port, "POST", JOBS, "ll", BODY, key)
                    self.assertEqual(code, 202)
                    self.assertIn("/pcm32000-s16le-mono/", result["profile"])
                    self.assertEqual(result["cache_hit"], key == "after")
                    path = f"{JOBS}/{result['job_id']}"
                    contract.await_condition(lambda: contract.request(port, "GET", path, "ll")[2]["state"] == "succeeded")
            shared.return_value.synthesize.assert_called_once()

    def test_batch_limit_only_for_registered_mode(self):
        """小説を外すと古い一括設定を無視し、再登録時には同じ値を検査する。"""
        with tempfile.TemporaryDirectory() as root:
            env = {
                "TTS_PROFILE_REVISION": "fixture-v1", "TTS_WORK_DIR": root, "TTS_PROVIDER": "runpod",
                "TTS_LL_TOKEN": contract.TOKENS["ll"], "TTS_NOVEL_TOKEN": contract.TOKENS["novel"],
            }

            # 空欄・数値以外・範囲外のいずれも、LL 単独なら参照しない。
            for value in ("", "removed", "0", "31"):
                stale = dict(env, TTS_BATCH_SECONDS=value)
                with self.subTest(value=value), patch.dict(os.environ, dict(stale, TTS_CONSUMERS="ll"), clear=True):
                    self.assertEqual(read_configuration().batch_seconds, 20)

                # 旧構成と小説単独では一括処理が有効なので、設定不備を隠さない。
                for active in (stale, dict(stale, TTS_CONSUMERS="novel")):
                    with self.subTest(value=value, mode=active.get("TTS_CONSUMERS")), \
                            patch.dict(os.environ, active, clear=True), self.assertRaises(ValueError):
                        read_configuration()

            # 上限・下限・従来の既定値は有効な一括処理にそのまま適用する。
            for value in (1, 30):
                with patch.dict(os.environ, dict(env, TTS_BATCH_SECONDS=str(value)), clear=True):
                    self.assertEqual(read_configuration().batch_seconds, value)
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(read_configuration().batch_seconds, 20)

    def test_single_consumer_http(self):
        """登録した一主体だけで起動し、他主体の全操作と許可外モードを拒否する。"""
        for name, mode, output in (("ll", "listening", "wav"), ("novel", "batch", "opus")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                self._exercise(name, mode, output, root)

    # 単一主体に必要な設定だけを用意し、送信と音声変換をモックに置き換える。
    def _exercise(self, name, mode, output, root):
        tokens = dict(contract.TOKENS)
        env = {
            "TTS_CONSUMERS": name, f"TTS_{name.upper()}_TOKEN": tokens[name],
            "TTS_WORK_DIR": root, "TTS_DB_PATH": str(Path(root) / "jobs.db"),
            "TTS_LL_WAV_RATE": "invalid-inactive-legacy-rate",
        }
        if name != "ll":
            env.update(TTS_LL_VOICES="!", TTS_LL_TOKEN="invalid")
        else:
            env["TTS_BATCH_SECONDS"] = ""
        env.update(TTS_PROVIDER="runpod", TTS_PROFILE_REVISION="fixture-v1",
                   TTS_RUNPOD_URL="http://127.0.0.1:1", TTS_RUNPOD_TOKEN="isolated-runpod-token",
                   TTS_NOVEL_VOICES="!" if name == "ll" else contract.VOICE)

        # 実際のループバックで認証・実行・配信を通す。外部への接続は作成しない。
        with patch.dict(os.environ, env, clear=True), \
                patch("translacat_tts.runtime.RunpodProvider") as shared, \
                patch("translacat_tts.ffmpeg_encoder.Encoder.encode", return_value=b"ready") as encode, \
                configured_service() as (app, _), contract.serving_api(app) as port:
            shared.return_value.synthesize.return_value = b"raw"
            voice = contract.VOICE
            paths = {route.path for route in app.routes}
            self.assertEqual(JOBS + "/batch" in paths, name == "novel")
            body = dict(BODY, voice=voice, mode=mode)
            bad = dict(body, mode="batch" if name == "ll" else "listening")
            self.assertEqual(contract.request(port, "POST", JOBS, name, bad, "bad")[0], 400)
            code, _, result = contract.request(port, "POST", JOBS, name, body, "same")
            self.assertEqual((code, result["format"]), (202, output))
            self.assertIn("/pcm24000-s16le-mono/", result["profile"])
            path = f"{JOBS}/{result['job_id']}"
            contract.await_condition(lambda: contract.request(port, "GET", path, name)[2]["state"] == "succeeded")

            # 正しい ID を知っていても未登録のトークンでは照会・停止・生成を行えない。
            for disabled in tokens.keys() - {name}:
                for verb, url in (("GET", path), ("GET", path + "/audio"), ("DELETE", path), ("POST", JOBS)):
                    self.assertEqual(contract.request(port, verb, url, disabled)[0], 401)
            self.assertEqual(contract.request(port, "GET", path + "/audio", name)[2], b"ready")
            self.assertEqual(contract.request(port, "POST", JOBS, name, body, "same")[0], 200)
            self.assertEqual(encode.call_args.args[1], output)
            shared.assert_called_once()
            shared.return_value.synthesize.assert_called_once()

    def test_disabled_persisted_request_cannot_reach_provider(self):
        """再起動前の別主体の待機行を有効な供給元に転送しない。"""
        shared = Mock()
        worker = Worker(Mock(), shared, Mock(), 20, allowed_voices={"ll": {contract.VOICE}})
        job = ClaimedJob("old", "novel", "例文", "ja", contract.VOICE, 1000, 2, 100)

        window = WorkWindow(time.monotonic() + 5, threading.Event())
        with self.assertRaisesRegex(ProviderError, "consumer_disabled"):
            worker._synthesize(job, window, ProviderMetrics())

        # 登録が続いても以前の音声を取り下げた場合は新しい許可一覧を使う。
        worker = Worker(Mock(), shared, Mock(), 20, allowed_voices={"novel": {"replacement"}})
        with self.assertRaisesRegex(ProviderError, "voice_disabled"):
            worker._synthesize(job, window, ProviderMetrics())
        shared.synthesize.assert_not_called()
