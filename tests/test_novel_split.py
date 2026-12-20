"""一括合成の PCM、文順、推定した文境界を検証する。"""

import io
import unittest
import wave

from translacat_tts.contract import ProviderError
from translacat_tts.novel_split import _envelope, split_sentences


class NovelSplitTest(unittest.TestCase):
    """文境界が既知の信号を使い、各標本が一度だけ元の位置に残ることも確認する。"""

    # 単位を 10 ms とし、最後にフレーム端数を含む PCM WAV を作る。
    @staticmethod
    def _wave(blocks, *, channels=1, rate=24000, width=2):
        pcm = bytearray()
        for periods, volume in blocks:
            sample = volume + 128 if width == 1 else volume
            raw = sample.to_bytes(width, "little", signed=width != 1)
            pcm.extend(raw * channels * (periods * rate // 100))
        pcm.extend(pcm[-7 * channels * width:])

        stream = io.BytesIO()
        with wave.open(stream, "wb") as output:
            output.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            output.writeframes(pcm)
        return stream.getvalue()

    # 各 WAV の形式と標本列を検査し、末尾を除いた境界を秒単位で返す。
    def _cuts(self, audio, texts):
        parts = split_sentences(audio, texts)
        self.assertEqual(len(texts), len(parts))
        restored = bytearray()
        cuts = []
        with wave.open(io.BytesIO(audio), "rb") as original:
            for part in parts:
                with wave.open(io.BytesIO(part), "rb") as result:
                    self.assertEqual(original.getparams()[:3], result.getparams()[:3])
                    self.assertGreater(result.getnframes(), 0)
                    restored.extend(result.readframes(result.getnframes()))
                    size = result.getsampwidth() * result.getnchannels()
                    cuts.append(len(restored) / size / result.getframerate())
            self.assertEqual(original.readframes(original.getnframes()), restored)
        return cuts[:-1]

    # 読点の短い休止を飛ばし、複数の長い無音の中央を選ぶ。
    def test_dialogue_pauses(self):
        signal = self._wave([
            (24, 0), (45, 5500), (8, 0), (49, 4200), (28, 0),
            (40, 1800), (20, 0), (99, -5600), (51, 0),
        ])
        texts = ["あの、ちょっと。", "「え？」", "また明日ね。"]
        self.assertEqual([1.40, 2.04], self._cuts(signal, texts))

    # 文字数が同じ場合も、漢字の多い文に長い発声を割り当てる。
    def test_kanji_and_short_kana(self):
        signal = self._wave([(125, 3600), (24, 0), (30, 3400), (24, 0), (90, 4700)])
        cuts = self._cuts(signal, ["横断歩道橋。", "ちょっとよ。"])
        self.assertEqual([1.91], cuts)

    # 完全な無音がない場合は推定した読みの近くにある低音量の区間を使う。
    def test_low_amplitude_fallback(self):
        signal = self._wave([(107, 3000), (9, 300), (84, 3100)])
        cut, = self._cuts(signal, ["だれだ？", "なにを？"])
        self.assertGreaterEqual(cut, 1.07)
        self.assertLessEqual(cut, 1.16)

    # 最大文数、非整数の 10 ms フレーム数、各 PCM 幅でも同じ順序を保つ。
    def test_full_group_and_wave_formats(self):
        for width in (1, 2, 3, 4):
            with self.subTest(width=width):
                signal = self._wave(
                    [(40, 88), (15, 0)] * 8, channels=2, rate=22050, width=width,
                )
                for index, cut in enumerate(self._cuts(signal, ["うん。"] * 8)):
                    self.assertAlmostEqual(0.475 + index * 0.55, cut, delta=0.02)

    # 静音がなく発声が連続するときにも文数を保つ。
    def test_continuous_audio(self):
        cuts = self._cuts(self._wave([(300, 600)]), ["音声。", "音声。", "音声。"])
        self.assertAlmostEqual(1, cuts[0], delta=0.04)
        self.assertAlmostEqual(2, cuts[1], delta=0.04)

    # 不正な入力、無音だけの波形、時間上限超過、途中で切れた WAV を成功扱いしない。
    def test_reject_invalid_inputs(self):
        signal = self._wave([(70, 1200)])
        for texts in ([], ["一"], ["一", "  "], ["あ"] * 9, ["あ" * 124, "い"]):
            with self.assertRaisesRegex(ProviderError, "invalid_sentence_group"):
                split_sentences(signal, texts)
        for audio in (self._wave([(100, 0)]), self._wave([(10, 500)])):
            with self.assertRaisesRegex(ProviderError, "invalid_sentence_alignment"):
                split_sentences(audio, ["一", "二"])
        for audio in (signal[:-10], b"invalid", self._wave([(3501, 400)])):
            with self.assertRaisesRegex(ProviderError, "invalid_provider_wav"):
                split_sentences(audio, ["一", "二"])


    # 負値の反転が隣の標本へ影響しないことを、全符号付き 16 ビット値で確認する。
    def test_every_pcm16_value_matches_scalar_absolute_mean(self):
        samples = [value for i in range(32768) for value in (i, -32768 + i)]
        samples.extend([-1, -32768, 0, 32767, 1])
        data = b"".join(value.to_bytes(2, "little", signed=True) for value in samples)

        # 大小の標本レート、非整数の 10 ms、ステレオ、末尾の端数を含める。
        for stride in (1, 80, 220, 240, 441, 480, 1920):
            with self.subTest(stride=stride):
                expected = []
                for i in range(0, len(samples), stride):
                    block = samples[i:i + stride]
                    expected.append(sum(map(abs, block)) / len(block))
                self.assertEqual(_envelope(data, 2, stride), expected)

    # 最大振幅の符号が切り替わる位置でも標本の重複や脱落を許さない。
    def test_clipped_stereo_and_short_tail(self):
        audio = self._wave(
            [(50, -32768), (20, 0), (50, 32767), (20, 0), (50, -32768)], channels=2,
        )
        self.assertEqual(self._cuts(audio, ["赤。", "青。", "白。"]), [0.6, 1.3])

        # 有声区間が不足する場合に推測で空の文を追加しない。
        short = self._wave([(60, 0), (8, -32768), (60, 0)], channels=2)
        with self.assertRaisesRegex(ProviderError, "invalid_sentence_alignment"):
            split_sentences(short, ["赤。", "青。", "白。"])
