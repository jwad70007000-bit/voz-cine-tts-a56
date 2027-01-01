#!/usr/bin/env python3
"""Download Supertonic-3 int8 ONNX models and Supertonic VoiceLab assets."""

from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "app" / "src" / "main" / "assets" / "models"
RAW_DIR = ROOT / ".cache" / "raw_assets"

DOWNLOADS = [
    # Supertonic-3 int8 ONNX models (from sherpa-onnx mirror)
    (
        "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/duration_predictor.int8.onnx",
        MODELS_DIR / "duration_predictor.int8.onnx",
    ),
    (
        "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/text_encoder.int8.onnx",
        MODELS_DIR / "text_encoder.int8.onnx",
    ),
    (
        "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/vector_estimator.int8.onnx",
        MODELS_DIR / "vector_estimator.int8.onnx",
    ),
    (
        "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/vocoder.int8.onnx",
        MODELS_DIR / "vocoder.int8.onnx",
    ),
    (
        "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/tts.json",
        MODELS_DIR / "tts.json",
    ),
    # Official Supertonic-3 unicode indexer & reference female voice styles
    (
        "https://huggingface.co/Supertone/supertonic-3/resolve/main/onnx/unicode_indexer.json",
        RAW_DIR / "unicode_indexer.json",
    ),
    (
        "https://huggingface.co/Supertone/supertonic-3/resolve/main/voice_styles/F1.json",
        RAW_DIR / "F1.json",
    ),
    (
        "https://huggingface.co/Supertone/supertonic-3/resolve/main/voice_styles/F3.json",
        RAW_DIR / "F3.json",
    ),
    (
        "https://huggingface.co/Supertone/supertonic-3/resolve/main/voice_styles/F4.json",
        RAW_DIR / "F4.json",
    ),
    # Supertonic VoiceLab mature female base voice P01 (F, ~43y, MOS 3.424, PQ 7.84) + direction vectors
    (
        "https://raw.githubusercontent.com/franciscocarloserra/supertonic-voicelab/main/new-voices/P01.json",
        RAW_DIR / "P01.json",
    ),
    (
        "https://raw.githubusercontent.com/franciscocarloserra/supertonic-voicelab/main/vectors/gender.npz",
        RAW_DIR / "gender.npz",
    ),
    (
        "https://raw.githubusercontent.com/franciscocarloserra/supertonic-voicelab/main/vectors/mix_age.npz",
        RAW_DIR / "mix_age.npz",
    ),
    (
        "https://raw.githubusercontent.com/franciscocarloserra/supertonic-voicelab/main/vectors/mix_arousal.npz",
        RAW_DIR / "mix_arousal.npz",
    ),
    (
        "https://raw.githubusercontent.com/franciscocarloserra/supertonic-voicelab/main/vectors/mix_deep.npz",
        RAW_DIR / "mix_deep.npz",
    ),
    (
        "https://raw.githubusercontent.com/franciscocarloserra/supertonic-voicelab/main/vectors/mix_silky.npz",
        RAW_DIR / "mix_silky.npz",
    ),
    (
        "https://raw.githubusercontent.com/franciscocarloserra/supertonic-voicelab/main/vectors/mix_singsong.npz",
        RAW_DIR / "mix_singsong.npz",
    ),
    (
        "https://raw.githubusercontent.com/franciscocarloserra/supertonic-voicelab/main/vectors/mix_shrill.npz",
        RAW_DIR / "mix_shrill.npz",
    ),
    (
        "https://raw.githubusercontent.com/franciscocarloserra/supertonic-voicelab/main/vectors/speed_dp_only.npz",
        RAW_DIR / "speed_dp_only.npz",
    ),
]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.relative_to(ROOT)} ({dest.stat().st_size:,} bytes)")
        return
    print(f"[GET]  {url} -> {dest.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "VozCineTTS-Builder/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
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
    print("All assets downloaded successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
