#!/usr/bin/env python3
"""Real acoustic verification of Piper es_ES-sharvard-medium (sid=1) + CinemaMaster v3.0.

Measures:
1. /s/ vs /θ/ high-frequency sibilant energy (4,000–10,000 Hz) in REAL synthesized audio
   across 12 Castilian minimal pairs (both raw and post-CinemaMaster).
2. Median F0, final-syllable F0 contour (question lift vs authoritative settle), RMS, peak,
   and CPU RTF across all 5 situational profiles.
"""

import gzip
import json
import math
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "app" / "src" / "main" / "assets" / "castellano"
OUT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d0fce4cf-1853-43ca-83b0-4c4d4971afdb/scratch/v3_samples"
)
SR = 22050
SID_FEMALE = 1

MINIMAL_PAIRS = [
    ("casa", "caza"),
    ("coser", "cocer"),
    ("siervo", "ciervo"),
    ("poso", "pozo"),
    ("sima", "cima"),
    ("tasa", "taza"),
    ("asar", "azar"),
    ("sumo", "zumo"),
    ("seda", "ceda"),
    ("seno", "ceno"),
    ("siento", "ciento"),
    ("abrasar", "abrazar"),
]

SITUATIONS = {
    "CINE_NARRACION": {
        "text": "En la quietud de la madrugada, una sola decisión puede cambiar el destino de toda la ciudad.",
        "pitch_shift": -0.015, "speed_shift": -0.07, "liveliness": 0.08, "gain_db": 0.0,
        "warmth_d": 1.4, "presence_d": 0.3, "end_pitch": -0.020, "ambience": 1.0,
    },
    "AUTORIDAD_ALERTA": {
        "text": "¡Atención! Aviso importante: se requiere tu confirmación inmediata antes de continuar.",
        "pitch_shift": -0.028, "speed_shift": 0.01, "liveliness": -0.06, "gain_db": 1.5,
        "warmth_d": 0.4, "presence_d": 1.8, "end_pitch": -0.025, "ambience": 0.35,
    },
    "PREGUNTA_DINAMICA": {
        "text": "¿Qué película, noticia o audiolibro te apetece escuchar hoy en tu teléfono?",
        "pitch_shift": 0.025, "speed_shift": 0.02, "liveliness": 0.12, "gain_db": 0.0,
        "warmth_d": 0.0, "presence_d": 0.6, "end_pitch": 0.055, "ambience": 0.50,
    },
    "PROFESIONAL_CLARA": {
        "text": "Tienes dos mensajes nuevos en tu bandeja y una reunión a las diez y cuarto.",
        "pitch_shift": 0.0, "speed_shift": 0.0, "liveliness": 0.0, "gain_db": 0.0,
        "warmth_d": 0.0, "presence_d": 0.4, "end_pitch": -0.010, "ambience": 0.25,
    },
    "SERENA_CALMA": {
        "text": "Respira despacio, baja la luz y descansa. Todo está tranquilo esta noche.",
        "pitch_shift": -0.022, "speed_shift": -0.12, "liveliness": -0.08, "gain_db": -2.0,
        "warmth_d": 1.8, "presence_d": -1.4, "end_pitch": -0.030, "ambience": 0.90,
    },
}

UNSTRESSED = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a",
    "en", "con", "por", "para", "sin", "que", "y", "e", "o", "u", "me", "te", "se",
    "le", "les", "lo", "nos", "os", "mi", "tu", "su", "mis", "tus", "sus", "si", "ni",
}


def load_lexicon() -> dict[str, str]:
    lex = {}
    with gzip.open(ASSETS / "diccionario.bin", "rt", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "\t" in line:
                w, p = line.split("\t", 1)
                lex[w] = p
    return lex


def phonemize_text(text: str, lex: dict[str, str]) -> str:
    import re
    tokens = re.findall(r"[^\W\d_]+|[,.;:!?¿¡—…\"()]", text.replace("...", "…"), flags=re.UNICODE)
    out = []
    prev = ""
    for tok in tokens:
        if len(tok) == 1 and tok in ",.;:!?¿¡—…\"()":
            if tok in "¿¡":
                continue
            elif tok in "—\"()":
                if out and out[-1] not in ",.;:!?":
                    out.append(",")
            elif tok == "…":
                out.append("...")
            else:
                out.append(tok)
            prev = ""
            continue
        w = lex.get(tok.lower(), "")
        if not w:
            fallback = {"abrasar": "aβɾasˈaɾ", "abrazar": "aβɾaθˈaɾ"}
            w = fallback.get(tok.lower(), "")
            if not w:
                raise KeyError(f"Palabra no encontrada en diccionario: {tok}")
        if prev:
            last = prev[-1]
            after_nasal = last in ("n", "m", "ŋ")
            if prev.endswith("n") and out and out[-1].endswith("n"):
                first = next((c for c in w if c not in "ˈˌ"), "")
                rep = "m" if first in "bpm" else ("ŋ" if first == "ɡ" else "n")
                out[-1] = out[-1][:-1] + rep
            if w.startswith("b") and not after_nasal:
                w = "β" + w[1:]
            elif w.startswith("ɡ") and not after_nasal:
                w = "ɣ" + w[1:]
            elif w.startswith("d") and not after_nasal and last != "l":
                w = "ð" + w[1:]
        if out and out[-1] not in ",.;:!?":
            out.append(" ")
        elif out and out[-1] in ",.;:!?":
            out.append(" ")
        out.append(w)
        prev = w
    res = "".join(out).strip().rstrip(",")
    if res and res[-1] not in ".!?;:":
        res += "."
    return res


def encode_piper(phonemes: str, id_map: dict[str, list[int]]) -> np.ndarray:
    start = id_map["^"]
    pad = id_map["_"]
    end = id_map["$"]
    seq = list(start) + list(pad)
    for c in phonemes:
        if c in id_map:
            seq.extend(id_map[c])
            seq.extend(pad)
    seq.extend(end)
    return np.array([seq], dtype=np.int64)


def biquad(x: np.ndarray, k: tuple[float, ...]) -> np.ndarray:
    y = np.empty_like(x)
    x1 = x2 = y1 = y2 = 0.0
    b0, b1, b2, a1, a2 = k
    for i in range(len(x)):
        v = b0 * float(x[i]) + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, float(x[i])
        y2, y1 = y1, v
        y[i] = v
    return y


def high_pass(f: float, sr: int):
    w = 2 * math.pi * f / sr
    al = math.sin(w) / (2 * 0.707)
    a0 = 1 + al
    return ((1 + math.cos(w)) / 2 / a0, -(1 + math.cos(w)) / a0, (1 + math.cos(w)) / 2 / a0, -2 * math.cos(w) / a0, (1 - al) / a0)


def peak_eq(f: float, q: float, db: float, sr: int):
    g = 10.0 ** (db / 40.0)
    w = 2 * math.pi * f / sr
    al = math.sin(w) / (2 * q)
    a0 = 1 + al / g
    return ((1 + al * g) / a0, -2 * math.cos(w) / a0, (1 - al * g) / a0, -2 * math.cos(w) / a0, (1 - al / g) / a0)


def rms_speech(x: np.ndarray) -> float:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    gate = peak * 0.03
    sel = x[np.abs(x) > gate]
    return float(np.sqrt(np.mean(sel ** 2))) if len(sel) else 0.0


def cinema_master(raw: np.ndarray, sr: int, pitch: float, end_pitch: float, warmth_db: float, presence_db: float, gain_db: float, ambience: float) -> np.ndarray:
    if len(raw) == 0:
        return raw
    if abs(pitch - 1.0) < 0.004 and abs(end_pitch) < 0.004:
        x = raw.copy()
    else:
        peak_val = float(np.max(np.abs(raw)))
        gate = peak_val * 0.04
        speech_end = len(raw) - 1
        if gate > 0:
            while speech_end > 0 and abs(raw[speech_end]) < gate:
                speech_end -= 1
        contour_len = max(1, int(0.26 * sr))
        contour_start = max(0, speech_end - contour_len)
        has_contour = abs(end_pitch) >= 0.004 and speech_end > contour_start + sr // 50
        inv_c = 1.0 / (speech_end - contour_start) if has_contour else 0.0
        out = []
        pos = 0.0
        last = len(raw) - 1
        while pos < len(raw) - 1:
            k = int(pos)
            t = pos - k
            a = raw[max(0, min(last, k - 1))]
            b = raw[max(0, min(last, k))]
            c = raw[max(0, min(last, k + 1))]
            d = raw[max(0, min(last, k + 2))]
            out.append(b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))))
            inst = pitch
            if has_contour and pos >= contour_start:
                u = min(1.0, max(0.0, (pos - contour_start) * inv_c))
                shape = 0.5 * (1.0 - math.cos(math.pi * u))
                inst *= (1.0 + end_pitch * shape)
            pos += min(1.35, max(0.65, inst))
        x = np.array(out, dtype=np.float32)

    x = biquad(x, high_pass(70.0, sr))
    if warmth_db > 0.05:
        x = biquad(x, peak_eq(205.0, 0.85, warmth_db * 0.6, sr))
    if abs(presence_db) > 0.05:
        x = biquad(x, peak_eq(2850.0, 0.95, presence_db * 0.7, sr))

    if ambience > 0.02:
        d1 = max(1, int(0.011 * sr))
        d2 = max(1, int(0.019 * sr))
        g1 = 0.045 * min(1.0, max(0.0, ambience))
        g2 = 0.028 * min(1.0, max(0.0, ambience))
        alpha = 1.0 - math.exp(-2.0 * math.pi * 3500.0 / sr)
        dry = x.copy()
        lp = 0.0
        for i in range(len(x)):
            s1 = float(dry[i - d1]) if i >= d1 else 0.0
            s2 = float(dry[i - d2]) if i >= d2 else 0.0
            lp += alpha * ((s1 * g1 + s2 * g2) - lp)
            x[i] = dry[i] + lp

    thr = rms_speech(x) * 1.25
    if thr > 0:
        att = math.exp(-1.0 / (0.006 * sr))
        rel = math.exp(-1.0 / (0.120 * sr))
        env = 0.0
        for i in range(len(x)):
            a = abs(float(x[i]))
            env = att * env + (1 - att) * a if a > env else rel * env + (1 - rel) * a
            if env > thr:
                x[i] *= math.sqrt(thr / env)

    rms = rms_speech(x)
    if rms > 1e-5:
        target = 10.0 ** ((-19.0 + gain_db) / 20.0)
        g = min(12.0, target / rms)
        scaled = x * g
        a = np.abs(scaled)
        x = np.where(a <= 0.80, scaled, np.sign(scaled) * (0.80 + 0.18 * (1.0 - np.exp(-(a - 0.80) / 0.18))))
    n = min(sr // 200, len(x) // 2)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x.astype(np.float32)


def sibilant_band_db(wav: np.ndarray, sr: int = SR) -> float:
    """98th percentile frame energy in the 4,000–10,000 Hz sibilant band (dB)."""
    win = int(0.025 * sr)
    hop = int(0.005 * sr)
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    band = (freqs >= 4000.0) & (freqs <= 10000.0)
    energies = []
    for i in range(0, max(1, len(wav) - win), hop):
        seg = wav[i : i + win]
        if len(seg) < win:
            break
        spec = np.abs(np.fft.rfft(seg * hann)) ** 2
        energies.append(float(np.mean(spec[band])))
    if not energies:
        return -100.0
    p98 = float(np.percentile(energies, 98))
    return 10.0 * math.log10(max(p98, 1e-12))


def estimate_f0_series(wav: np.ndarray, sr: int = SR) -> np.ndarray:
    fl, hop = int(0.04 * sr), int(0.015 * sr)
    mn, mx = int(sr / 360), int(sr / 85)
    if len(wav) < fl:
        return np.array([])
    ens = [float(np.mean(wav[i : i + fl] ** 2)) for i in range(0, len(wav) - fl, hop)]
    th = np.percentile(ens, 55)
    fs = []
    for i in range(0, len(wav) - fl, hop):
        fr = wav[i : i + fl]
        if float(np.mean(fr ** 2)) < th:
            continue
        fr = fr - np.mean(fr)
        c = np.correlate(fr, fr, mode="full")[fl - 1 :]
        if c[0] <= 0:
            continue
        lag = int(np.argmax(c[mn:mx])) + mn
        if c[lag] / c[0] > 0.45:
            fs.append(sr / lag)
    return np.array(fs, dtype=np.float32)


def save_wav(path: Path, wav: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def render_plan(sit_cfg: dict, maturity=0.50, authority=0.55, smooth=0.55, expr=0.85, speed_factor=0.98):
    pitch = max(0.78, min(1.06, (1.0 - 0.16 * maturity) * (1.0 + sit_cfg["pitch_shift"] * expr)))
    speed = max(0.5, min(3.0, speed_factor * (1.0 + sit_cfg["speed_shift"] * expr)))
    return {
        "length_scale": pitch / speed,
        "noise_scale": max(0.38, min(0.82, 0.60 + sit_cfg["liveliness"] * expr - 0.08 * (authority - 0.5))),
        "noise_w": max(0.45, min(0.95, 0.75 + sit_cfg["liveliness"] * expr - 0.20 * (authority - 0.5))),
        "pitch": pitch,
        "warmth_db": max(0.0, min(6.5, 5.0 * smooth + sit_cfg["warmth_d"] * expr)),
        "presence_db": max(-2.0, min(4.5, 3.0 * authority + sit_cfg["presence_d"] * expr)),
        "gain_db": sit_cfg["gain_db"] * expr,
        "end_pitch": max(-0.05, min(0.075, sit_cfg["end_pitch"] * expr)),
        "ambience": max(0.0, min(1.0, sit_cfg["ambience"] * smooth * (0.5 + 0.5 * expr))),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ASSETS / "voz.json").read_text(encoding="utf-8"))
    id_map = cfg["phoneme_id_map"]
    lex = load_lexicon()
    print(f"Diccionario cargado: {len(lex):,} palabras")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ASSETS / "voz.onnx"), opts, providers=["CPUExecutionProvider"])

    def synth_raw(text: str, plan: dict) -> tuple[np.ndarray, float, str]:
        ph = phonemize_text(text, lex)
        inp = encode_piper(ph, id_map)
        t0 = time.time()
        wav = sess.run(
            None,
            {
                "input": inp,
                "input_lengths": np.array([inp.shape[1]], dtype=np.int64),
                "scales": np.array([plan["noise_scale"], plan["length_scale"], plan["noise_w"]], dtype=np.float32),
                "sid": np.array([SID_FEMALE], dtype=np.int64),
            },
        )[0].reshape(-1).astype(np.float32)
        return wav, time.time() - t0, ph

    prof_plan = render_plan(SITUATIONS["PROFESIONAL_CLARA"])
    print("\n=== 1. DISTINCIÓN ACÚSTICA REAL /s/ vs /θ/ (4–10 kHz, 12 PARES) ===")
    print(f"{'Par':18s} | {'IPA s':12s} | {'IPA z':12s} | {'Raw Δ dB':>8s} | {'Master Δ dB':>11s} | Estado")
    print("-" * 82)
    raw_deltas, master_deltas = [], []
    passed = 0
    for ws, wz in MINIMAL_PAIRS:
        raw_s, _, ph_s = synth_raw(ws, prof_plan)
        raw_z, _, ph_z = synth_raw(wz, prof_plan)
        ms = cinema_master(raw_s, SR, prof_plan["pitch"], prof_plan["end_pitch"], prof_plan["warmth_db"], prof_plan["presence_db"], prof_plan["gain_db"], prof_plan["ambience"])
        mz = cinema_master(raw_z, SR, prof_plan["pitch"], prof_plan["end_pitch"], prof_plan["warmth_db"], prof_plan["presence_db"], prof_plan["gain_db"], prof_plan["ambience"])

        d_raw = sibilant_band_db(raw_s) - sibilant_band_db(raw_z)
        d_mst = sibilant_band_db(ms) - sibilant_band_db(mz)
        raw_deltas.append(d_raw)
        master_deltas.append(d_mst)
        ok = d_mst >= 4.0
        if ok:
            passed += 1
        print(f"{ws + '/' + wz:18s} | {ph_s:12s} | {ph_z:12s} | {d_raw:+8.2f} | {d_mst:+11.2f} | {'PASS' if ok else 'FAIL'}")

    print("-" * 82)
    print(f"Aprobados (Δ >= 4 dB post-master): {passed}/{len(MINIMAL_PAIRS)}")
    print(f"Media Raw Δ:    {np.mean(raw_deltas):+.2f} dB (min {np.min(raw_deltas):+.2f}, max {np.max(raw_deltas):+.2f})")
    print(f"Media Master Δ: {np.mean(master_deltas):+.2f} dB (min {np.min(master_deltas):+.2f}, max {np.max(master_deltas):+.2f})")

    print("\n=== 2. EXPRESIVIDAD SITUACIONAL (MISMA LOCUTORA ~40 AÑOS, CINE + AUTORIDAD) ===")
    print(f"{'Situación':20s} | {'Dur':>5s} | {'F0 med':>7s} | {'Final F0':>8s} | {'Δ cad.':>7s} | {'RMS':>5s} | {'Peak':>5s} | {'RTF':>5s}")
    print("-" * 86)
    f0_medians = []
    for name, scfg in SITUATIONS.items():
        plan = render_plan(scfg)
        raw, elapsed, _ = synth_raw(scfg["text"], plan)
        mst = cinema_master(raw, SR, plan["pitch"], plan["end_pitch"], plan["warmth_db"], plan["presence_db"], plan["gain_db"], plan["ambience"])
        dur = len(mst) / SR
        f0s = estimate_f0_series(mst)
        med = float(np.median(f0s)) if len(f0s) else 0.0
        tail = float(np.median(f0s[-max(4, len(f0s) // 6):])) if len(f0s) >= 6 else med
        cad = ((tail / med) - 1.0) * 100.0 if med > 0 else 0.0
        rms = float(np.sqrt(np.mean(mst ** 2)))
        peak = float(np.max(np.abs(mst)))
        has_bad = bool(np.isnan(mst).any() or np.isinf(mst).any() or peak >= 0.99)
        f0_medians.append(med)
        save_wav(OUT_DIR / f"{name.lower()}.wav", mst, SR)
        print(f"{name:20s} | {dur:4.2f}s | {med:5.1f}Hz | {tail:6.1f}Hz | {cad:+6.1f}% | {rms:.3f} | {peak:.3f} | {elapsed/dur:.2f}x{' BAD' if has_bad else ''}")

    ratio = max(f0_medians) / min(f0_medians) if min(f0_medians) > 0 else 99.0
    print(f"Coherencia de locutora (F0 max / F0 min): {ratio:.3f} (objetivo < 1.12)")

    if passed < 10:
        raise SystemExit(f"FALLO: solo {passed}/12 pares distinguidos")
    if ratio >= 1.12:
        raise SystemExit(f"FALLO: coherencia F0 demasiado dispersa ({ratio:.3f})")
    print("\nVERIFICACIÓN ACÚSTICA v3.0 SUPERADA ✅")


if __name__ == "__main__":
    main()
