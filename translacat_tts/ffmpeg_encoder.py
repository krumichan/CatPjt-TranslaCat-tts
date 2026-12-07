"""合成元 PCM を所定の WAV または 24 kbps Ogg Opus に変換する。"""

import io
import subprocess
import tempfile
import wave
from pathlib import Path

from .contract import MAX_AUDIO_BYTES, ProviderError, WorkWindow


class Encoder:
    """PCM WAV を LL の WAV または小説用 Ogg Opus に揃える。"""

    def __init__(self, ffmpeg: str, work_dir: Path, wav_rate: int):
        """ffmpeg の実行ファイル、一時保存領域、LL 出力レートを設定する。"""
        self._ffmpeg = ffmpeg
        self._work_dir = work_dir
        self._wav_rate = wav_rate

    def encode(self, audio: bytes, output_format: str, speed_milli: int, window: WorkWindow) -> bytes:
        """空や不正な WAV を拒否し、途切れのない結果を期限内に返す。"""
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

                # PCM 形式と速度が要求どおりなら、期限だけ確認して再エンコードを避ける。
                if (
                    output_format == "wav"
                    and speed_milli == 1000
                    and (rate, pcm.getnchannels(), pcm.getsampwidth()) == (self._wav_rate, 1, 2)
                ):
                    window.remaining()
                    return audio
        except (wave.Error, EOFError) as error:
            raise ProviderError("invalid_provider_wav") from error

        # 一時ファイルを所有するプロセスが停止してから、出力の公開または削除に進む。
        options = (["-c:a", "pcm_s16le", "-ar", str(self._wav_rate)] if output_format == "wav" else
                   ["-c:a", "libopus", "-b:a", "24k", "-vbr", "off", "-frame_duration", "20",
                    "-application", "voip", "-f", "ogg"])
        speed_filter = ["-af", f"atempo={speed_milli / 1000:.3f}"] if speed_milli != 1000 else []
        with tempfile.TemporaryDirectory(prefix="encode-", dir=self._work_dir) as directory:
            source = Path(directory) / "input.wav"
            target = Path(directory) / ("output.wav" if output_format == "wav" else "output.ogg")
            # 入出力はこの区間専用の一時領域に置く。ソースの書き込みが終わってからエンコーダーに渡す。
            source.write_bytes(audio)
            command = [self._ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-map_metadata", "-1",
                       "-ac", "1", *speed_filter, *options, str(target)]
            try:
                # 待機中も作業期限と取り消しを確認する。処理途中で抜けるときは子を停止してから領域を解放する。
                with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child:
                    try:
                        while child.poll() is None:
                            window.cancelled.wait(min(window.remaining(), 0.025))
                        window.remaining()
                        if child.returncode != 0:
                            raise ProviderError("encoding_failed")
                    finally:
                        if child.poll() is None:
                            child.kill()

                # 正常終了したプロセスの出力だけを読み、保存できる最大サイズを確認する。
                with target.open("rb") as output:
                    result = output.read(MAX_AUDIO_BYTES + 1)
                if 0 < len(result) <= MAX_AUDIO_BYTES:
                    return result
            except OSError:
                raise ProviderError("encoding_unavailable") from None
        raise ProviderError("encoding_failed")
