#!/usr/bin/env python3
"""Verify downloaded Supertonic-3 int8 ONNX models + Valeria Cine style vectors."""

import json
import math
import re
import time
from pathlib import Path
from unicodedata import normalize
import wave

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "app" / "src" / "main" / "assets" / "models"
VOICES_DIR = ROOT / "app" / "src" / "main" / "assets" / "voices"
OUT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d0fce4cf-1853-43ca-83b0-4c4d4971afdb/scratch/voice_samples"
)

TTL_SHAPE = (50, 256)
DP_SHAPE = (8, 16)
TTL_SIZE = 50 * 256


def load_style_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    arr = np.frombuffer(path.read_bytes(), dtype="<f4")
    ttl = arr[:TTL_SIZE].reshape(TTL_SHAPE).copy()
    dp = arr[TTL_SIZE:].reshape(DP_SHAPE).copy()
    return ttl, dp


def renorm_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


def preprocess_text(text: str, lang: str = "es") -> str:
    text = normalize("NFKD", text)
    replacements = {
        "–": "-",
        "‑": "-",
        "—": "-",
        "_": " ",
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "´": "'",
        "`": "'",
        "[": " ",
        "]": " ",
        "|": " ",
        "/": " ",
        "#": " ",
        "→": " ",
        "←": " ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    text = re.sub(r"[♥☆♡©\\]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not re.search(r"[.!?;:,'\"')\]}…。」』】〉》›»]$", text):
        text += "."
    return f"<{lang}>{text}</{lang}>"


def estimate_f0(wav: np.ndarray, sr: int) -> float:
    """Rough median F0 estimation using autocorrelation on voiced frames."""
    frame_len = int(0.04 * sr)
    hop = int(0.02 * sr)
    min_lag = int(sr / 360)  # max 360 Hz
    max_lag = int(sr / 85)   # min 85 Hz
    energy_thresh = np.percentile(
        [np.mean(wav[i : i + frame_len] ** 2) for i in range(0, len(wav) - frame_len, hop)],
        60,
    )
    f0s = []
    for i in range(0, len(wav) - frame_len, hop):
        frame = wav[i : i + frame_len]
        if np.mean(frame ** 2) < energy_thresh or energy_thresh < 1e-6:
            continue
        frame = frame - np.mean(frame)
        corr = np.correlate(frame, frame, mode="full")[frame_len - 1 :]
        if corr[0] <= 0:
            continue
        seg = corr[min_lag:max_lag]
        lag = int(np.argmax(seg)) + min_lag
        if corr[lag] / corr[0] > 0.35:
            f0s.append(sr / lag)
    return float(np.median(f0s)) if f0s else 0.0


def save_wav(path: Path, wav: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(wav, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def inspect_session(name: str, sess: ort.InferenceSession) -> None:
    print(f"\n=== {name} ===")
    print("  Inputs :")
    for inp in sess.get_inputs():
        print(f"    - {inp.name}: shape={inp.shape}, type={inp.type}")
    print("  Outputs:")
    for out in sess.get_outputs():
        print(f"    - {out.name}: shape={out.shape}, type={out.type}")


def main() -> None:
    cfg = json.loads((MODELS_DIR / "tts.json").read_text(encoding="utf-8"))
    sr = cfg["ae"]["sample_rate"]
    base_chunk_size = cfg["ae"]["base_chunk_size"]
    ccf = cfg["ttl"]["chunk_compress_factor"]
    ldim = cfg["ttl"]["latent_dim"]
    indexer = np.frombuffer((MODELS_DIR / "unicode_indexer.bin").read_bytes(), dtype="<i4")

    print(f"Config: sample_rate={sr}, base_chunk_size={base_chunk_size}, ccf={ccf}, ldim={ldim}, indexer_len={len(indexer)}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    providers = ["CPUExecutionProvider"]

    dp_sess = ort.InferenceSession(str(MODELS_DIR / "duration_predictor.int8.onnx"), opts, providers=providers)
    enc_sess = ort.InferenceSession(str(MODELS_DIR / "text_encoder.int8.onnx"), opts, providers=providers)
    vec_sess = ort.InferenceSession(str(MODELS_DIR / "vector_estimator.int8.onnx"), opts, providers=providers)
    voc_sess = ort.InferenceSession(str(MODELS_DIR / "vocoder.int8.onnx"), opts, providers=providers)

    inspect_session("duration_predictor", dp_sess)
    inspect_session("text_encoder", enc_sess)
    inspect_session("vector_estimator", vec_sess)
    inspect_session("vocoder", voc_sess)

    base_ttl, base_dp = load_style_bin(VOICES_DIR / "base_valeria.bin")
    vecs = {}
    for k in ("gender", "age", "arousal", "deep", "silky", "singsong", "shrill", "speed"):
        vecs[k] = load_style_bin(VOICES_DIR / f"vec_{k}.bin")

    test_cases = [
        (
            "cine_narracion",
            "En la quietud de la madrugada, una sola decisión puede cambiar el destino de toda una ciudad.",
            {"deep": 0.4, "silky": 0.8, "shrill": -0.3, "arousal": 0.15},
            0.95,
        ),
        (
            "autoridad_alerta",
            "¡Atención! Aviso importante: se requiere su confirmación inmediata antes de continuar.",
            {"deep": 0.55, "arousal": 0.7, "silky": -0.2},
            1.04,
        ),
        (
            "pregunta_dinamica",
            "¿Qué película o audiolibro te gustaría escuchar ahora mismo en tu teléfono?",
            {"singsong": 1.0, "arousal": 0.45, "silky": 0.3},
            1.02,
        ),
        (
            "profesional_clara",
            "Tiene dos mensajes nuevos en su bandeja de entrada y una reunión a las diez.",
            {"deep": 0.2, "silky": 0.4, "arousal": 0.2},
            1.02,
        ),
        (
            "serena_calma",
            "Respira despacio, baja la mirada y descansa. Todo está tranquilo esta noche.",
            {"silky": 1.2, "arousal": -0.6, "deep": 0.2},
            0.93,
        ),
    ]

    total_step = 6
    rng = np.random.default_rng(42)

    print("\n=== SYNTHESIS VERIFICATION (Valeria Cine) ===")
    all_ok = True
    for name, text, delta, speed in test_cases:
        ttl = base_ttl.copy()
        dp = base_dp.copy()
        for k, v in delta.items():
            ttl += v * vecs[k][0]
            dp += v * vecs[k][1]
        ttl = renorm_rows(ttl)[None, :, :]
        dp = renorm_rows(dp)[None, :, :]

        proc = preprocess_text(text, "es")
        ids_list = []
        for ch in proc:
            cp = ord(ch)
            if 0 <= cp < len(indexer) and indexer[cp] >= 0:
                ids_list.append(int(indexer[cp]))
        text_ids = np.array([ids_list], dtype=np.int64)
        text_mask = np.ones((1, 1, text_ids.shape[1]), dtype=np.float32)

        t0 = time.time()
        dur_raw = dp_sess.run(None, {"text_ids": text_ids, "style_dp": dp, "text_mask": text_mask})[0]
        dur = np.array(dur_raw, dtype=np.float32).reshape(-1) / speed

        text_emb = enc_sess.run(None, {"text_ids": text_ids, "style_ttl": ttl, "text_mask": text_mask})[0]

        wav_len = int(dur[0] * sr)
        chunk_size = base_chunk_size * ccf
        latent_len = (wav_len + chunk_size - 1) // chunk_size
        latent_dim = ldim * ccf
        xt = rng.standard_normal((1, latent_dim, latent_len)).astype(np.float32)
        latent_mask = np.ones((1, 1, latent_len), dtype=np.float32)
        total_step_np = np.array([total_step], dtype=np.float32)

        for step in range(total_step):
            cur_step_np = np.array([step], dtype=np.float32)
            xt = vec_sess.run(
                None,
                {
                    "noisy_latent": xt,
                    "text_emb": text_emb,
                    "style_ttl": ttl,
                    "text_mask": text_mask,
                    "latent_mask": latent_mask,
                    "current_step": cur_step_np,
                    "total_step": total_step_np,
                },
            )[0]

        wav = voc_sess.run(None, {"latent": xt})[0].reshape(-1)
        wav = wav[: min(len(wav), wav_len)]
        elapsed = time.time() - t0

        has_nan = bool(np.isnan(wav).any() or np.isinf(wav).any())
        rms = float(np.sqrt(np.mean(wav ** 2)))
        peak = float(np.max(np.abs(wav)))
        duration_s = len(wav) / sr
        f0 = estimate_f0(wav, sr)
        rtf = elapsed / max(duration_s, 1e-6)

        ok = (not has_nan) and rms > 0.02 and 1.5 <= duration_s <= 12.0 and peak > 0.1
        all_ok = all_ok and ok
        out_wav = OUT_DIR / f"{name}.wav"
        save_wav(out_wav, wav, sr)
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name:18s} dur={duration_s:.2f}s rms={rms:.3f} peak={peak:.3f} f0={f0:.1f}Hz elapsed={elapsed:.2f}s (RTF={rtf:.2f}x) -> {out_wav.name}"
        )

    if not all_ok:
        raise SystemExit("One or more verification checks failed!")
    print("\nAll 5 situational voice checks PASSED!")


if __name__ == "__main__":
    main()
