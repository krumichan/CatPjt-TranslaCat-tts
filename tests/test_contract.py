"""LL、小説、Runpod の境界を一時 DB と loopback HTTP で検証する。"""

import base64
import http.client
import io
import json
import math
import os
import socket
import sqlite3
import struct
import subprocess
import tempfile
import threading
import time
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import uvicorn

from translacat_tts.ffmpeg_encoder import Encoder
from translacat_tts.contract import JobRequest, now_ms
from translacat_tts.providers import RunpodProvider
from translacat_tts.service import JOBS, configured_service, create_app
from translacat_tts.store import Store
from translacat_tts.worker import Worker


TOKENS = {"novel": "mock-novel-isolation-token", "ll": "mock-listening-isolation-token"}
VOICE = "Ono_Anna"
TERMINAL = {"succeeded", "failed", "expired", "cancelled"}


# 合成モデルの代わりに、実際にデコードできる短い合成波を作る。
def tone() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 24_000, 0, "NONE", ""))
        frames = (round(3500 * math.sin(2 * math.pi * 440 * index / 24_000)) for index in range(7200))
        wav.writeframes(b"".join(struct.pack("<h", frame) for frame in frames))
    return output.getvalue()


def ogg_packets(data: bytes):
    """検証用の Ogg lacing から元の Opus パケットを取り出す。"""
    offset = 0
    packet = bytearray()
    while offset < len(data):
        if data[offset:offset + 4] != b"OggS" or len(data) - offset < 27:
            raise ValueError("invalid_ogg_page")

        # lacing を先に読み、255 バイトの区間は次の区間へ持ち越してからパケットを返す。
        start = offset + 27
        segments = data[start:start + data[offset + 26]]
        offset = start + len(segments)
        for length in segments:
            packet.extend(data[offset:offset + length])
            offset += length
            if length < 255:
                yield bytes(packet)
                packet.clear()

    # 末尾の一部しか読めなかったページやパケットを成功として扱わない。
    if offset != len(data) or packet:
        raise ValueError("incomplete_ogg_packet")


def opus_packet_ms(packet: bytes) -> float:
    """Opus TOC の設定とフレーム数からパケットの音声時間を求める。"""
    configuration, mode = packet[0] >> 3, packet[0] & 3
    if configuration < 12:
        frame_ms = (10, 20, 40, 60)[configuration & 3]
    elif configuration < 16:
        frame_ms = (10, 20)[configuration & 1]
    else:
        frame_ms = (2.5, 5, 10, 20)[configuration & 3]

    # 各 TOC の設定で選んだ一フレームの時間に、パケットのモードで決まるフレーム数を掛ける。
    frames = (1, 2, 2, packet[1] & 63)[mode]
    return frame_ms * frames


@contextmanager
def serving(server):
    """検証用サーバーを動かし、スレッド終了まで待つ。"""
    with server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def serving_api(app):
    """FastAPI 本体を一時ループバックに起動し、テスト後に終了を待つ。"""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        config = uvicorn.Config(app, access_log=False, log_level="warning", lifespan="off", proxy_headers=False)
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
        thread.start()
        try:
            # 待ち受けが確認できるまでは URL を渡さず、未起動と API 障害を区別する。
            await_condition(lambda: server.started)
            yield port
        finally:
            server.should_exit = True
            thread.join()


def request(port, method, path, consumer, body=None, key=None):
    """認証トークンで API を呼び、ステータスと本文を取得する。"""
    headers = {}
    if consumer:
        headers["Authorization"] = f"Bearer {TOKENS[consumer]}"
    if body is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(body)
    if key:
        headers["Idempotency-Key"] = key

    # 本文は媒体型に従い JSON またはバイト列で返す。取得に失敗してもソケットを閉じる。
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        media = response.getheader("Content-Type")
        data = response.read()
        return response.status, media, json.loads(data) if media == "application/json" else data
    finally:
        connection.close()


def await_condition(check, seconds=5):
    """終端や観測点まで有限時間だけ待機する。"""
    expires = time.monotonic() + seconds
    while time.monotonic() < expires:
        result = check()
        if result:
            return result

        time.sleep(0.01)
    raise AssertionError("condition timed out")


class RunpodMock(BaseHTTPRequestHandler):
    """実払いなしで Runpod の非同期 API の順序と取消を観測する。"""

    def _send(self, payload, status=200):
        # 模擬の HTTP 終端を実サーバーと同じ JSON フレーミングで返す。
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        # 合成入力をアクセスログへ書かない。
        pass

    def do_POST(self):
        """供給元呼び出しと停止要求を記録する。"""
        if self.headers.get("Authorization") != "Bearer isolated-runpod-token":
            self._send({}, 401)
            return

        # 先に依頼を記録する。応答を失う試験でも供給元が一度処理したことを観測できるようにする。
        if self.path == "/run":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            identifier = str(len(self.server.calls))
            self.server.calls.append(body)
            if body["input"]["text"] == "transport lost":
                self._send({}, 503)
                return

            self._send({"id": identifier, "status": "IN_QUEUE"})
        elif self.path.startswith("/cancel/"):
            self.server.cancels.append(self.path.rsplit("/", 1)[1])
            self._send({"status": "CANCELLED", "delayTime": 11})
        else:
            self._send({}, 404)

    def do_GET(self):
        """指定のシナリオに従って実行状態、成功音声、供給元障害を返す。"""
        if self.headers.get("Authorization") != "Bearer isolated-runpod-token":
            self._send({}, 401)
            return

        # 以前の受付で採番した ID からシナリオを再現し、別の実行に状態を混ぜない。
        identifier = self.path.rsplit("/", 1)[1]
        text = self.server.calls[int(identifier)]["input"]["text"]
        if (text == "hold" and not self.server.release.is_set()) or text in ("cancel running", "running timeout"):
            self._send({"status": "IN_PROGRESS", "delayTime": 11})
        elif text == "provider failure":
            self._send({"status": "FAILED", "executionTime": 9, "error": "fixture secret error"})
        else:
            self._send({
                "status": "COMPLETED", "delayTime": 11, "executionTime": 23,
                "output": {"wav_base64": self.server.wav_b64, "cold_start_ms": 7,
                           "provider_cost_usd_micros": 4},
            })


class ContractTest(unittest.TestCase):
    """実 API、実エンコード、合成供給元の切り離しを検証する。"""

    def setUp(self):
        """各テストに分離 DB、模擬 Runpod、HTTP サーバーを作成する。"""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=os.getenv("TTS_TEST_ROOT"))))
        mock = ThreadingHTTPServer(("127.0.0.1", 0), RunpodMock)
        mock.release = threading.Event()
        mock.calls, mock.cancels = [], []
        mock.wav_b64 = base64.b64encode(tone()).decode("ascii")
        self.mock = mock
        mock_port = self.enterContext(serving(mock))

        # 供給元とストアを先に立ち上げ、ワーカーが必要な資源を利用できる状態で受付を始める。
        self.store = self._make_store()
        self.addCleanup(self.store.close)
        ffmpeg = os.getenv("TTS_FFMPEG", "ffmpeg")
        provider = RunpodProvider(f"http://127.0.0.1:{mock_port}", "isolated-runpod-token", poll_seconds=0.025)
        worker = Worker(self.store, provider, Encoder(ffmpeg, self.root, 24_000), 20)
        self.worker = worker
        worker.thread.start()
        self.addCleanup(worker.close)

        # HTTP を最後に登録すると、テスト終了時は HTTP、ワーカー、ストアの順に停止する。
        self.port = self.enterContext(serving_api(create_app(
            TOKENS, {VOICE}, worker, getattr(self.store, "erase_content", None),
        )))

    # 共通の HTTP 契約を DB アダプターごとに同じフィクスチャで検証する。
    def _make_store(self):
        return Store(self.root / "jobs.sqlite3", "runpod/fixture-v1", 500)

    # 同じ内部契約を LL と小説の両方から使用する。
    def _submit(self, consumer, key, text, **options):
        return request(self.port, "POST", JOBS, consumer, {"text": text, "language": "ja", "voice": VOICE,
                                                          **options}, key)

    # API 上の終端と、最後の観測値を確認する。
    def _terminal(self, consumer, job):
        def read():
            status = request(self.port, "GET", f"{JOBS}/{job['job_id']}", consumer)[2]
            return status if status["state"] in TERMINAL else None
        return await_condition(read)

    def test_interactive_deadline_and_codecs_overtake_395_batch(self):
        """395件の待機中に低バッファと LL が EDF 順で先行し、両コーデックを確認する。"""
        # 一区間を実行中の状態に留め、競合する待機区間を作る。
        initial = self._submit("novel", "held", "hold", mode="batch")[2]
        await_condition(lambda: len(self.mock.calls) == 1)
        for index in range(395):
            code, _, batch = self._submit("novel", f"395-{index}", f"batch {index}", mode="batch")
            self.assertEqual((code, batch["state"]), (202, "queued"))
        expiry = self._submit("novel", "expires", "expired pending", mode="batch",
                              deadline_ms=now_ms() + 150)[2]
        offered = now_ms()
        ll = self._submit("ll", "listening", "聞き取りのテストです。", mode="listening")[2]
        novel = self._submit("novel", "urgent", "小説の合成テストです。", mode="playback",
                             buffer_ms=500, deadline_ms=offered + 10_000)[2]
        self.assertEqual(ll["deadline_ms"] - ll["accepted_ms"], 45_000)
        self.assertEqual(self._terminal("novel", expiry)["state"], "expired")
        self.mock.release.set()

        # 供給元の順序、異なるサービスの音声アクセス権、各段階の観測値を確認する。
        ll_done = self._terminal("ll", ll)
        novel_done = self._terminal("novel", novel)
        self.assertEqual(self._terminal("novel", initial)["state"], "succeeded")
        self.assertEqual([call["input"]["job_id"] for call in self.mock.calls[:3]],
                         [initial["job_id"], novel["job_id"], ll["job_id"]])
        self.assertEqual([novel_done["state"], ll_done["state"]], ["succeeded", "succeeded"])
        metrics = ll_done["metrics"]
        self.assertGreater(metrics["queue_ms"], 0)
        self.assertLess(metrics["total_ms"], 30_000)
        self.assertGreaterEqual(metrics["total_ms"], metrics["queue_ms"])
        self.assertEqual((metrics["provider_queue_ms"], metrics["cold_start_ms"],
                          metrics["provider_execution_ms"], metrics["provider_cost_usd_micros"]), (11, 7, 23, 4))
        self.assertEqual(request(self.port, "GET", f"{JOBS}/{ll['job_id']}", "novel")[0], 404)

        # WAV PCM と、実際の Ogg Opus の20 ms・60バイトパケット（24 kbps）を読む。
        code, media, data = request(self.port, "GET", f"{JOBS}/{ll['job_id']}/audio", "ll")
        self.assertEqual((code, media), (200, "audio/wav"))
        with wave.open(io.BytesIO(data), "rb") as pcm:
            self.assertEqual((pcm.getframerate(), pcm.getnchannels(), pcm.getsampwidth()), (24_000, 1, 2))
            self.assertGreater(pcm.getnframes(), 0)
        code, media, data = request(self.port, "GET", f"{JOBS}/{novel['job_id']}/audio", "novel")
        self.assertEqual((code, media, data[:4]), (200, "audio/ogg; codecs=opus", b"OggS"))
        path = self.root / "novel.ogg"
        path.write_bytes(data)
        header, tags, *packets = ogg_packets(data)
        self.assertEqual((header[:8], header[9], tags[:8]), (b"OpusHead", 1, b"OpusTags"))
        self.assertTrue(packets)
        self.assertTrue(all(len(packet) == 60 and opus_packet_ms(packet) == 20 for packet in packets))
        subprocess.run(
            [os.getenv("TTS_FFMPEG", "ffmpeg"), "-v", "error", "-nostdin", "-xerror",
             "-i", str(path), "-f", "null", "-"], check=True, capture_output=True,
        )
        if path := os.getenv("TTS_TEST_METRICS_FILE"):
            report = {"queued_batch_jobs": 395, "dispatch_order": ["active_batch", "low_buffer", "listening"],
                      "novel_packet_bytes": 60, "nominal_packet_ms": 20, "ll_wave_rate_hz": 24_000,
                      "ll": ll_done, "novel": novel_done}
            Path(path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def test_idempotency_success_reuse_and_cancellation(self):
        """重複、取消、再依頼で余分な供給元呼び出しや音声の公開が起きない。"""
        # 最初の区間を保持して、同時再送と別キーの待機を競合させる。
        code, _, active = self._submit("ll", "active", "hold")
        self.assertEqual(code, 202)
        await_condition(lambda: len(self.mock.calls) == 1)
        with ThreadPoolExecutor(max_workers=4) as callers:
            duplicates = list(callers.map(lambda _: self._submit("ll", "active", "hold"), range(8)))
        self.assertTrue(all(code == 200 and job["job_id"] == active["job_id"] for code, _, job in duplicates))
        self.assertEqual(self._submit("ll", "active", "different")[0], 409)
        follower = self._submit("ll", "different-key", "hold")[2]
        queued = self._submit("ll", "queued", "never send")[2]
        self.assertEqual(request(self.port, "DELETE", f"{JOBS}/{queued['job_id']}", "ll")[2]["state"], "cancelled")
        self.mock.release.set()
        self.assertEqual(self._terminal("ll", active)["state"], "succeeded")
        self.assertTrue(self._terminal("ll", follower)["cache_hit"])

        # 完了済みの成功再利用は0費用で、実行中取消は供給元に伝わる。
        cached = self._submit("ll", "cached", "hold")[2]
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(cached["metrics"]["provider_cost_usd_micros"], 0)
        self.assertEqual(len(self.mock.calls), 1)
        running = self._submit("ll", "cancel-running", "cancel running")[2]
        await_condition(lambda: len(self.mock.calls) == 2)
        request(self.port, "DELETE", f"{JOBS}/{running['job_id']}", "ll")
        self.assertEqual(self._terminal("ll", running)["state"], "cancelled")
        self.assertEqual(self.mock.cancels, ["1"])
        self.assertEqual(request(self.port, "GET", f"{JOBS}/{running['job_id']}/audio", "ll")[0], 409)
        self.assertEqual(self._submit("ll", "cancel-running", "cancel running")[2]["state"], "cancelled")

    def test_invalid_input_and_unreported_cost(self):
        """期限と入力制限を適用し、支出不明や供給元エラーの詳細を適切に扱う。"""
        self.assertEqual(request(self.port, "GET", f"{JOBS}/{'0' * 32}", None)[0], 401)
        self.assertEqual(self._submit("ll", "long", "X" * 161)[0], 400)
        self.assertEqual(self._submit("ll", "past", "past", deadline_ms=now_ms() - 1)[0], 400)

        # 受付を拒否する条件と、受付後の供給元エラーで費用が不明な場合を別々に確認する。
        fault = self._submit("ll", "fault", "provider failure")[2]
        result = self._terminal("ll", fault)
        self.assertEqual((result["state"], result["error"]), ("failed", "runpod_job_failed"))
        self.assertIsNone(result["metrics"]["provider_cost_usd_micros"])
        self.assertEqual(result["metrics"]["provider_execution_ms"], 9)

    def test_transport_loss_is_not_resent_and_timeout_requests_cancel(self):
        """受付結果が不明な依頼を再送せず、既知 ID の期限切れは供給元に通知する。"""
        # ID が返らない要求は実行されたか分からないため、再照会が新しい合成を起こさないことを確認する。
        lost = self._submit("ll", "lost", "transport lost")[2]
        result = self._terminal("ll", lost)
        self.assertEqual((result["state"], result["error"]), ("failed", "runpod_unavailable"))
        self.assertEqual(self._submit("ll", "lost", "transport lost")[0], 200)
        self.assertEqual(len(self.mock.calls), 1)

        # 供給元 ID を得た要求は期限切れまで待ち、その ID に対してだけ取消が届くことを確認する。
        in_flight = self._submit("ll", "running-timeout", "running timeout", deadline_ms=now_ms() + 700)[2]
        await_condition(lambda: len(self.mock.calls) == 2)
        result = self._terminal("ll", in_flight)
        self.assertEqual((result["state"], result["error"]), ("expired", "deadline_exceeded"))
        self.assertEqual(self.mock.cancels, ["1"])
        self.assertGreaterEqual(self.mock.calls[1]["policy"]["ttl"], 10_000)
        self.assertEqual(self.mock.calls[1]["policy"]["executionTimeout"], 5000)

    def test_standalone_configuration_and_wav_speed(self):
        """他サービスなしで起動し、設定された供給元、認証、WAV 速度を検証する。"""
        env = {
            "TTS_LL_TOKEN": TOKENS["ll"], "TTS_NOVEL_TOKEN": TOKENS["novel"],
            "TTS_PROFILE_REVISION": "configured-fixture", "TTS_WORK_DIR": str(self.root),
            "TTS_DB_PATH": str(self.root / "standalone.sqlite3"), "TTS_PROVIDER": "runpod", "TTS_STORAGE": "sqlite",
            "TTS_RUNPOD_URL": f"http://127.0.0.1:{self.mock.server_port}", "TTS_RUNPOD_TOKEN": "isolated-runpod-token",
            "TTS_HOST": "127.0.0.1", "TTS_PORT": "0", "TTS_VOICES": VOICE, "TTS_LL_WAV_RATE": "24000",
        }

        # 独立構成で本物の HTTP を経由し、生成完了後の WAV をデコードしてフレーム数で比較する。
        with patch.dict(os.environ, env), configured_service() as (app, _), serving_api(app) as port:
            self.assertEqual(request(port, "GET", "/healthz", None)[0], 200)
            body = {"text": "速度のテスト", "voice": VOICE, "language": "ja", "speed": 1.4}
            code, _, job = request(port, "POST", JOBS, "ll", body, "speed")
            self.assertEqual(code, 202)
            path = f"{JOBS}/{job['job_id']}"
            audio = await_condition(lambda: request(port, "GET", path + "/audio", "ll")[2]
                                    if request(port, "GET", path, "ll")[2]["state"] == "succeeded" else None)
            with wave.open(io.BytesIO(audio), "rb") as pcm:
                self.assertLess(pcm.getnframes(), 7_200)

            # 同じ受付キーで速度を変える要求は元の出力を上書きせず、競合として返る。
            self.assertEqual(request(port, "POST", JOBS, "ll", {**body, "speed": 1.0}, "speed")[0], 409)


class StoreTest(unittest.TestCase):
    """再起動時のキュー維持と既存試行の扱いを検証する。"""

    def test_owner_recovery_and_promotion(self):
        """第二の所有者を拒否し、同キーで待機中の区間を昇格できる。"""
        with tempfile.TemporaryDirectory(dir=os.getenv("TTS_TEST_ROOT")) as directory:
            path = Path(directory) / "jobs.sqlite3"
            store = Store(path, "fixture", 10)
            try:
                accepted = now_ms()
                self.assertRaises(sqlite3.OperationalError, Store, path, "fixture", 10)
                base = {"text": "読む", "voice": VOICE, "language": "ja"}
                queued = JobRequest.parse({**base, "mode": "batch"}, "novel", accepted, {VOICE})
                another = JobRequest.parse({**base, "text": "次", "mode": "batch"}, "novel", accepted, {VOICE})
                remaining = store.submit("novel", "remaining", another, accepted)[0]
                early = store.submit("novel", "promoted", queued, accepted)[0]
                urgent = JobRequest.parse({**base, "mode": "playback", "buffer_ms": 0},
                                          "novel", accepted, {VOICE})
                self.assertEqual(store.submit("novel", "promoted", urgent, accepted), (early, True))
                self.assertEqual(store.claim().job_id, early)
            finally:
                store.close()

            # いったん所有権を解放してから復元し、実行中だった仕事と待機中の仕事を別々に確認する。
            recovered = Store(path, "fixture", 10)
            try:
                previous = recovered.status("novel", early)
                self.assertEqual((previous["state"], previous["error"]), ("failed", "worker_interrupted"))
                self.assertIsNone(previous["metrics"]["provider_cost_usd_micros"])
                self.assertEqual(recovered.claim().job_id, remaining)
            finally:
                recovered.close()

    def test_other_service_schema_is_rejected(self):
        """別サービスのスキーマには、同じバージョンでも TTS の初期化を適用しない。"""
        with tempfile.TemporaryDirectory(dir=os.getenv("TTS_TEST_ROOT")) as directory:
            path = Path(directory) / "not-tts.sqlite3"
            with sqlite3.connect(path) as db:
                db.executescript("CREATE TABLE other_business (id INTEGER); PRAGMA user_version = 1;")
            db.close()

            # 初期化を拒否した後に他サービスのテーブルが残り、TTS 用へ置き換わっていないことを確認する。
            with self.assertRaisesRegex(ValueError, "unsupported_tts_schema"):
                Store(path, "fixture", 10)
            with sqlite3.connect(path) as db:
                tables = db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
                self.assertEqual(tables, [("other_business",)])
            db.close()
