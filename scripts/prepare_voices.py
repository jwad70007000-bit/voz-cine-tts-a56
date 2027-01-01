#!/usr/bin/env python3
"""Prepare binary voice style vectors and unicode_indexer.bin for Android."""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "app" / "src" / "main" / "assets" / "models"
VOICES_DIR = ROOT / "app" / "src" / "main" / "assets" / "voices"
RAW_DIR = ROOT / ".cache" / "raw_assets"

TTL_SHAPE = (50, 256)
DP_SHAPE = (8, 16)
EXPECTED_FLOATS = TTL_SHAPE[0] * TTL_SHAPE[1] + DP_SHAPE[0] * DP_SHAPE[1]  # 12928
EXPECTED_BYTES = EXPECTED_FLOATS * 4  # 51712


def renorm_rows(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


def load_json_style(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ttl = np.array(data["style_ttl"]["data"], dtype=np.float32).reshape(TTL_SHAPE)
    dp = np.array(data["style_dp"]["data"], dtype=np.float32).reshape(DP_SHAPE)
    return ttl, dp


def load_npz_vec(path: Path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(path)
    ttl = z["ttl"].astype(np.float32).reshape(TTL_SHAPE)
    dp = z["dp"].astype(np.float32).reshape(DP_SHAPE)
    return ttl, dp


def write_style_bin(path: Path, ttl: np.ndarray, dp: np.ndarray) -> None:
    payload = np.concatenate([
        ttl.astype("<f4").reshape(-1),
        dp.astype("<f4").reshape(-1),
    ])
    assert payload.size == EXPECTED_FLOATS
    raw = payload.tobytes()
    assert len(raw) == EXPECTED_BYTES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    print(f"[BIN]  {path.relative_to(ROOT)} ({len(raw):,} bytes)")


def main() -> None:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Convert unicode_indexer.json -> unicode_indexer.bin (little-endian int32)
    idx_json = RAW_DIR / "unicode_indexer.json"
    with open(idx_json, "r", encoding="utf-8") as f:
        indexer = np.array(json.load(f), dtype="<i4")
    idx_bin = MODELS_DIR / "unicode_indexer.bin"
    idx_bin.write_bytes(indexer.tobytes())
    print(f"[BIN]  {idx_bin.relative_to(ROOT)} ({len(indexer)} entries, {idx_bin.stat().st_size:,} bytes)")

    # Load base voices: F1 (warm expressive female) + P01 (mature ~43y female, MOS 3.424, PQ 7.84)
    f1_ttl, f1_dp = load_json_style(RAW_DIR / "F1.json")
    p01_ttl, p01_dp = load_json_style(RAW_DIR / "P01.json")
    base_ttl = 0.5 * f1_ttl + 0.5 * p01_ttl
    base_dp = 0.5 * f1_dp + 0.5 * p01_dp

    # Load direction vectors
    vec_map = {
        "gender": "gender.npz",
        "age": "mix_age.npz",
        "arousal": "mix_arousal.npz",
        "deep": "mix_deep.npz",
        "silky": "mix_silky.npz",
        "singsong": "mix_singsong.npz",
        "shrill": "mix_shrill.npz",
        "speed": "speed_dp_only.npz",
    }
    vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, fname in vec_map.items():
        ttl, dp = load_npz_vec(RAW_DIR / fname)
        vecs[key] = (ttl, dp)
        write_style_bin(VOICES_DIR / f"vec_{key}.bin", ttl, dp)

    # Sculpt "Valeria Cine": warm 40-year-old authoritative cinematic female voice (~185 Hz F0)
    val_ttl = (
        base_ttl
        + 0.3 * vecs["deep"][0]
        + 0.5 * vecs["silky"][0]
        - 0.3 * vecs["shrill"][0]
        + 0.15 * vecs["arousal"][0]
        - 0.15 * vecs["speed"][0]
    )
    val_dp = (
        base_dp
        + 0.3 * vecs["deep"][1]
        + 0.5 * vecs["silky"][1]
        - 0.3 * vecs["shrill"][1]
        + 0.15 * vecs["arousal"][1]
        - 0.15 * vecs["speed"][1]
    )
    val_ttl = renorm_rows(val_ttl)
    val_dp = renorm_rows(val_dp)
    write_style_bin(VOICES_DIR / "base_valeria.bin", val_ttl, val_dp)
    print("Voice binary assets prepared successfully.")


if __name__ == "__main__":
    main()
