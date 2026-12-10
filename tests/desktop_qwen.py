"""空の検証 DB で CUDA のコールド・ウォーム LL と小説を実測する。"""

import hashlib
import io
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

from tests.test_contract import TERMINAL, await_condition, request, serving_api
from translacat_tts.contract import now_ms
from translacat_tts.service import JOBS, configured_service


# 受付前から音声取得後までを一回の呼び出しとして計測する。
def synthesize(port, consumer, key, text, out, **options):
    started = time.monotonic()
    code, _, job = request(port, "POST", JOBS, consumer, {
        "text": text, "language": "ja", "voice": "Ono_Anna", **options,
    }, key)
    if code != 202:
        return {"name": key, "http_status": code, "reply": job}
    url = f"{JOBS}/{job['job_id']}"

    # ジョブの全段階を確認できるように、成功音声と失敗時のメトリクスを回収する。
    def terminal():
        latest = request(port, "GET", url, consumer)[2]
        return latest if latest["state"] in TERMINAL else None

    final = await_condition(terminal, seconds=35)
    result = {"name": key, "job": final}
    if final["state"] == "succeeded":
        status, media, audio = request(port, "GET", url + "/audio", consumer)
        result["audio_status"] = status
        if status == 200:
            file = out / f"{key}.{final['format']}" if consumer == "ll" else out / f"{key}.ogg"
            file.write_bytes(audio)
            result.update(media_type=media, bytes=len(audio), sha256=hashlib.sha256(audio).hexdigest())
            if consumer == "ll":
                with wave.open(io.BytesIO(audio), "rb") as pcm:
                    result.update(sample_rate=pcm.getframerate(), channels=pcm.getnchannels(),
                                  sample_bytes=pcm.getsampwidth(), duration_ms=round(1000 * pcm.getnframes()
                                                                                  / pcm.getframerate()))
    result["caller_ms"] = round((time.monotonic() - started) * 1000)
    return result


def main() -> int:
    """実測・音声・INT4 の証拠を保存し、基準に届かなければ非ゼロを返す。"""
    path = Path(sys.argv[1]).resolve(strict=True)
    baseline_gpu = read_device_memory()
    with configured_service() as (app, worker), serving_api(app) as port:
        results = [
            synthesize(port, "ll", "ll-cold",
                       "明日の遠足は、雨の場合は中止になります。朝七時に学校から連絡しますので、家を出る前に確認してください。"
                       "遠足が中止でも、お弁当は持ってきてください。", path, mode="listening"),
            synthesize(port, "ll", "ll-warm",
                       "駅で友だちに会ったら、まず荷物をロッカーに入れましょう。予定より早く着いたら、改札の右で待っていてください。",
                       path, mode="listening"),
            synthesize(port, "novel", "novel-playback", "窓の向こうに、朝の光が静かに差し込んだ。", path,
                       mode="playback", buffer_ms=1000, deadline_ms=now_ms() + 30_000),
        ]
        evidence = worker.provider.evidence
        resident_gpu = read_device_memory()

    # 呼び出しごとの30秒基準と、コールドとウォームの計測が区別できることを判定する。
    passed = all(result.get("audio_status") == 200 and result["bytes"] > 0 for result in results)
    passed = passed and all(
        item["caller_ms"] <= 30_000 and item.get("duration_ms", 0) > 0 and item["sample_bytes"] == 2
        and item["channels"] == 1 for item in results[:2]
    )
    passed = (passed and results[0]["job"]["metrics"]["cold_start_ms"] > 0
              and results[1]["job"]["metrics"]["cold_start_ms"] == 0
              and bool(evidence.get("cuda_talker_q4_0")) and bool(evidence.get("cuda_code_predictor_q4_0"))
              and bool(evidence.get("last_process_peak_rss_bytes")) and bool(resident_gpu))
    report = {"passed": passed, "cuda_int4_evidence": evidence, "jobs": results,
              "gpu_device_memory_mib": {"baseline": baseline_gpu, "while_resident": resident_gpu}}
    (path / "qwen-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0 if passed else 1


def read_device_memory() -> list[dict]:
    """GPU 全体の使用 MiB を採取し、子プロセス RSS と区別する。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=3,
        )

        # GPU 名に含まれる区切り文字を保つため、右端のメモリ二列だけを分けて MiB の整数にする。
        devices = [line.rsplit(",", 2) for line in result.stdout.splitlines()]
        return [{"device": name.strip(), "used_mib": int(used), "capacity_mib": int(total)}
                for name, used, total in devices]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


if __name__ == "__main__":
    raise SystemExit(main())
