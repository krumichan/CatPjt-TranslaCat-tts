"""固定リビジョンの公開ファイルを検証し、ワーカー画像へ配置する。"""

import hashlib
import pathlib
import shutil
import urllib.request


REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"
BASE = f"https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/resolve/{REVISION}"
LFS = {
    "model.safetensors": (1829344272, "180b3b10eb1c9f1b4db7806d5475bae3071c0243c299d49926bab1da3b6946f6"),
    "speech_tokenizer/model.safetensors": (
        682293092, "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"
    ),
}
GIT = {
    "config.json": (4494, "4e923f500f5c3eeb78d44072e7049b28817c2e04"),
    "generation_config.json": (245, "1872b16d4535564abf2db5d6debe6cddd82b7f2e"),
    "merges.txt": (1671839, "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
    "preprocessor_config.json": (127, "0525dd953bb9241912f7147666f0d535165d5d4f"),
    "speech_tokenizer/config.json": (2336, "06cc8dc4c5ec8a1929086b71b98c313020d9268b"),
    "speech_tokenizer/configuration.json": (76, "ab58e2eaf53cd14a1a2a7527d9261ceea93a24cd"),
    "speech_tokenizer/preprocessor_config.json": (234, "ba40914f4f49ab98a8ca545d4892ef7291a39592"),
    "tokenizer_config.json": (7344, "6ff9fd60cc623bb54bbd603cbd418c97a11528d7"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
}


def place(name: str, expected_size: int, expected_hash: str, large: bool) -> None:
    """一時ファイルを取得し、固定のサイズとハッシュを検証してから公開する。"""
    target = pathlib.Path("/checkpoint") / name
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(target.suffix + ".download")
    with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as source, pending.open("wb") as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)
    if pending.stat().st_size != expected_size:
        raise RuntimeError(f"checkpoint_size_mismatch:{name}")

    # 重みは LFS の SHA-256、通常ファイルは Git blob の SHA-1 で照合する。
    if large:
        with pending.open("rb") as data:
            actual = hashlib.file_digest(data, "sha256").hexdigest()
    else:
        actual = hashlib.sha1(f"blob {expected_size}\0".encode() + pending.read_bytes()).hexdigest()
    if actual != expected_hash:
        raise RuntimeError(f"checkpoint_hash_mismatch:{name}")
    pending.replace(target)
    print(f"verified {name} {expected_size} {actual}", flush=True)


for filename, (size, digest) in GIT.items():
    place(filename, size, digest, False)
for filename, (size, digest) in LFS.items():
    place(filename, size, digest, True)

# Keep the upstream model attribution with the redistributed checkpoint.
with urllib.request.urlopen("https://www.apache.org/licenses/LICENSE-2.0.txt", timeout=30) as response:
    pathlib.Path("/checkpoint/LICENSE-APACHE-2.0").write_bytes(response.read())
pathlib.Path("/checkpoint/UPSTREAM").write_text(
    BASE.replace("/resolve/", "/tree/") + "\nLicense: Apache-2.0\n",
    encoding="utf-8",
)
