#!/usr/bin/env python3
"""Download Kokoro-82M v1.0 ONNX (int8 quantized) and Castilian Spanish + blend voice packs."""

from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
KOKORO_DIR = ROOT / "app" / "src" / "main" / "assets" / "kokoro"
VOICES_DIR = KOKORO_DIR / "voices"

BASE_URL = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main"

DOWNLOADS = [
    (f"{BASE_URL}/onnx/model_quantized.onnx", KOKORO_DIR / "model_quantized.onnx"),
    (f"{BASE_URL}/tokenizer.json", KOKORO_DIR / "tokenizer.json"),
    # Native Castilian Spanish (Spain) anchor voices
    (f"{BASE_URL}/voices/ef_dora.bin", VOICES_DIR / "ef_dora.bin"),
    (f"{BASE_URL}/voices/em_alex.bin", VOICES_DIR / "em_alex.bin"),
    # Mature, silky & authoritative companion voices for subtle cinema blending
    (f"{BASE_URL}/voices/bf_isabella.bin", VOICES_DIR / "bf_isabella.bin"),
    (f"{BASE_URL}/voices/bf_emma.bin", VOICES_DIR / "bf_emma.bin"),
    (f"{BASE_URL}/voices/af_kore.bin", VOICES_DIR / "af_kore.bin"),
    (f"{BASE_URL}/voices/af_nicole.bin", VOICES_DIR / "af_nicole.bin"),
]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.relative_to(ROOT)} ({dest.stat().st_size:,} bytes)")
        return
    print(f"[GET]  {url} -> {dest.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "VozCineTTS-Builder/2.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"[DONE] {dest.relative_to(ROOT)} ({dest.stat().st_size:,} bytes)")


def main() -> int:
    for url, dest in DOWNLOADS:
        download(url, dest)
    print("All Kokoro-82M Castilian assets downloaded successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
