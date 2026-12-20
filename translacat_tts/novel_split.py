"""日本語の一括合成 PCM を、読みの長さと静音区間から文ごとに分割する。"""

import io
import sys
import unicodedata
import wave

from .contract import MAX_AUDIO_BYTES, ProviderError, validate_pcm


# 読みの概算は切り位置の探索にだけ使う。合成に送る表記やキャッシュキーは変更しない。
def _reading_weight(text: str) -> float:
    units = 0.0
    punctuation = False
    for char in unicodedata.normalize("NFKC", text):
        if char.isspace() or char in "「」『』【】（）()“”\"'":
            continue
        if char in "。!?、,.…:;":
            if not punctuation:
                units += 1.3
            punctuation = True
            continue

        # 拗音・小書き母音は直前の拍に含める。促音、撥音、長音は一拍と数える。
        punctuation = False
        if char in "ゃゅょぁぃぅぇぉャュョァィゥェォ":
            units += 0.1
        elif "\u3400" <= char <= "\u9fff" or char == "々" or char.isdecimal():
            units += 1.85
        else:
            units += 1.0
    return max(2.0, units + 0.7)


# 16 ビット PCM は標本ごとの Python 整数を作らず、10 ms 単位で絶対値の総和を求める。
def _pcm16_envelope(data: bytes, stride: int) -> list[float]:
    size = stride * 2
    low_bits = int.from_bytes(b"\x01\x00" * stride, "little")
    result = []
    for start in range(0, len(data), size):
        block = data[start:start + size]
        packed = int.from_bytes(block, "little")

        # 16 ビットごとの符号を最下位へ写す。負の標本だけ全ビットを反転し、絶対値から 1 を引いた値にする。
        signs = (packed >> 15) & low_bits
        magnitudes = (packed ^ (signs * 0xFFFF)).to_bytes(len(block), "little")

        # 下位・上位バイトの和に負数の個数を戻す。-32768 や末尾の短い区間も丸めない。
        total = sum(magnitudes[::2]) + 256 * sum(magnitudes[1::2]) + signs.bit_count()
        result.append(total / (len(block) // 2))
    return result


# 約 10 ms ごとの平均絶対振幅を左右チャンネル込みで求める。PCM 自体は加工しない。
def _envelope(data: bytes, width: int, stride: int) -> list[float]:
    if width == 2:
        return _pcm16_envelope(data, stride)
    if width == 4 and sys.byteorder == "little":
        samples = memoryview(data).cast("i")
        return [
            sum(map(abs, samples[i:i + stride])) / min(stride, len(samples) - i)
            for i in range(0, len(samples), stride)
        ]

    # WAV の 8 bit は符号なし、24 bit は 3 バイトのリトルエンディアン。
    result = []
    for i in range(0, len(data), stride * width):
        block = data[i:i + stride * width]
        if width == 1:
            total = sum(abs(sample - 128) for sample in block)
        else:
            total = sum(
                abs(int.from_bytes(block[k:k + width], "little", signed=True))
                for k in range(0, len(block), width)
            )
        result.append(total * width / len(block))
    return result


# 長い無音の中心を優先する。無音がない早口には近傍で最も音量の低い候補も残す。
def _boundaries(levels: list[float], reference: float) -> list[tuple[int, float]]:
    quiet = reference * 0.05
    options = []
    i = 1
    while i < len(levels) - 1:
        if levels[i] <= quiet:
            start = i
            while i < len(levels) and levels[i] <= quiet:
                i += 1
            length = i - start
            if length >= 4:
                options.append((start + length // 2, 3.0 / (1 + (length / 8) ** 2)))
            else:
                options.append((start + length // 2, 3.0))
            continue

        # 発声中は 40 ms ごとに一候補だけ残し、切れ目をまたぐ音量に応じて減点する。
        start = i
        while i < min(start + 4, len(levels) - 1) and levels[i] > quiet:
            i += 1
        cut = min(range(start, i), key=lambda k: levels[k - 1] + levels[k])
        volume = (levels[cut - 1] + levels[cut]) / (2 * reference)
        options.append((cut, 4.0 + min(4.0, volume * 5.0)))
    return options


# 全文の切れ目をまとめて決める。局所的な休止の取り違えで後続文を空にしない。
def _align(levels: list[float], texts: list[str]) -> list[int]:
    reference = max(sorted(levels)[len(levels) * 4 // 5], max(levels) * 0.04)
    active = [0]
    for level in levels:
        active.append(active[-1] + int(level > reference * 0.05))
    if active[-1] < 3 * len(texts):
        raise ProviderError("invalid_sentence_alignment")

    # 先頭と末尾の無音はそれぞれ最初と最後の文に戻す。推定発声長には含めない。
    start = active.index(1) - 1
    end = active.index(active[-1])
    weights = [_reading_weight(text) for text in texts]
    scale = (end - start) / sum(weights)
    options = _boundaries(levels, reference)
    paths = {start: (0.0, [])}

    # 文単位の長さの誤差と、冒頭からの累積誤差の両方で候補を比較する。
    target = float(start)
    for index, weight in enumerate(weights):
        expected = weight * scale
        target += expected
        spread = 16 + min(target - start, end - target) * 0.10

        # 同じ文で変わらない条件は一度だけ求める。候補と同点時の順序は入れ替えない。
        max_distance = min(400, 3 * spread)
        min_duration = max(8, expected * 0.25)
        max_duration = expected * 3 + 22
        duration_scale = 12 + 0.25 * expected
        choices = [(end, 0.0)] if index == len(texts) - 1 else options
        next_paths = {}
        for cut, penalty in choices:
            if abs(cut - target) > max_distance or not start < cut <= end:
                continue
            best = float("inf")
            best_path = None
            for previous, (cost, path) in paths.items():
                duration = cut - previous
                if duration < min_duration or duration > max_duration:
                    continue
                if active[cut] - active[previous] < 3:
                    continue
                score = cost + ((duration - expected) / duration_scale) ** 2
                if score < best:
                    best, best_path = score, path

            # 改善のたびに経路を複製せず、選ばれた一経路だけを次の文へ渡す。
            if best_path is not None:
                next_paths[cut] = (
                    best + penalty + ((cut - target) / spread) ** 2,
                    best_path + [cut],
                )
        if not next_paths:
            raise ProviderError("invalid_sentence_alignment")
        paths = next_paths
    return paths[end][1][:-1]


def split_sentences(raw: bytes, texts: list[str]) -> list[bytes]:
    """2〜8 文の PCM WAV を推定境界で分ける。各標本は元の順で一度だけ出力する。

    確定した文字時刻は得られないため、静音の乏しい区間は読みの長さを併用する。
    不正な WAV や発声を各文に割り当てられない入力では一部だけを返さず失敗する。
    """
    if (
        not 2 <= len(texts) <= 8
        or any(not isinstance(text, str) or not text.strip() for text in texts)
        or len("\n".join(texts)) > 125
    ):
        raise ProviderError("invalid_sentence_group")
    if len(raw) > MAX_AUDIO_BYTES:
        raise ProviderError("invalid_provider_wav")

    # 共用の PCM 条件を検査し、境界はチャンネルをまたがないフレーム単位で扱う。
    rate, channels, width = validate_pcm(raw)
    with wave.open(io.BytesIO(raw), "rb") as source:
        data = source.readframes(source.getnframes())
    step = round(rate / 100)
    levels = _envelope(data, width, step * channels)
    cuts = _align(levels, texts)

    # 最後の端数もそのまま含める。分割後に無音の挿入や削除は行わない。
    result = []
    left = 0
    for right in [cut * step * channels * width for cut in cuts] + [len(data)]:
        output = io.BytesIO()
        with wave.open(output, "wb") as part:
            part.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            part.writeframes(data[left:right])
        result.append(output.getvalue())
        left = right
    return result
