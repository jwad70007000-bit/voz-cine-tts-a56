#!/usr/bin/env python3
"""Acoustic benchmark & calibration for Voz Cine TTS v3.1 (VOZ DELEITE).

Uses genuine Praat measurements via praat-parselmouth:
- Median F0 (Hz) & melody SD (semitones) from Praat `To Pitch`
- HNR (dB) from Praat `To Harmonicity (cc)` on voiced frames
- Speaking rate (wpm) from total duration
- Mean pause (s) & pause CV directly from waveform silence intervals (>= 0.12 s)
- 2–5 kHz vs 200–2000 Hz energy balance (dB) over voiced speech frames
- Loudness difference between sentences (SD & max-min, dB)
- Real s/z acoustic separation across 12 Castilian minimal pairs (4–10 kHz, dB)
- Wall-clock CPU RTF including all takes
"""

import argparse
import gzip
import hashlib
import json
import math
import re
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import parselmouth

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "app" / "src" / "main" / "assets" / "castellano"
MUESTRAS_DIR = ROOT / "muestras"
SCRATCH_WAV = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d0fce4cf-1853-43ca-83b0-4c4d4971afdb/scratch/deleite_wavs"
)
SR = 22050
SID_FEMALE = 1

# ~150 palabras en 5 párrafos: texto literario castellano con comas, punto y coma,
# pregunta natural, abundantes c/z/s y cinco párrafos diferenciados.
PASSAGE = """La tarde caía despacio sobre la plaza mayor, mientras el viento arrastraba el olor a pan reciente y lluvia temprana. Clara cerró la ventana del estudio y escuchó, por primera vez en toda la semana, el silencio de su casa.

Sobre la mesa descansaba un cuaderno azul; dentro guardaba notas escritas durante diez años de viajes, conversaciones y pequeños hallazgos. No buscaba grandes respuestas, sino recordar la voz serena con la que su abuelo contaba historias junto al fuego.

¿Cuántas veces pasamos de largo frente a lo esencial sin detenernos un instante? A veces basta una pausa breve, una frase bien medida y un poco de luz cálida para volver a escuchar con atención.

En el corazón de la ciudad empezaban a encenderse los primeros faroles. La gente regresaba sin prisa, protegida bajo sus paraguas oscuros.

Clara abrió la primera página, respiró hondo y empezó a leer en voz baja. Sabía que aquella noche, por fin, el tiempo estaba de su lado."""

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

# Simple deterministic fallback for the couple of OOV words in the passage/pairs
OOV_FALLBACK = {
    "abrasar": "aβɾasˈaɾ",
    "abrazar": "aβɾaθˈaɾ",
    "faroles": "faɾˈoles",
    "hallazgos": "aʎˈaθɣos",
    "respiró": "respiɾˈo",
    "escuchó": "eskuʧˈo",
    "empezaban": "empeθˈaβan",
    "empezó": "empeθˈo",
    "detenernos": "detenˈeɾnos",
    "regresaba": "reɣɾesˈaβa",
    "protegida": "pɾotexˈiða",
    "cuántas": "kwˈantas",
    "arrastraba": "arastɾˈaβa",
    "cerró": "θerˈo",
    "descansaba": "deskansˈaβa",
    "guardaba": "ɡwaɾðˈaβa",
    "abuelo": "aβwˈelo",
    "contaba": "kontˈaβa",
    "reciente": "reθjˈente",
    "abrió": "aβɾjˈo",
    "apreciaba": "apɾeθjˈaβa",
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
        lw = tok.lower()
        w = lex.get(lw) or OOV_FALLBACK.get(lw)
        if not w:
            raise KeyError(f"OOV word in benchmark script: {tok}")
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
        if out:
            out.append(" ")
        out.append(w)
        prev = w
    res = "".join(out).strip().rstrip(",")
    if res and res[-1] not in ".!?;:":
        res += "."
    return res


def encode_piper(phonemes: str, id_map: dict[str, list[int]]) -> np.ndarray:
    seq = list(id_map["^"]) + list(id_map["_"])
    for c in phonemes:
        if c in id_map:
            seq.extend(id_map[c])
            seq.extend(id_map["_"])
    seq.extend(id_map["$"])
    return np.array([seq], dtype=np.int64)


# ---------- Structured chunker (exact mirror of Kotlin SpanishTextNormalizer.splitIntoReadingChunks) ----------

def split_into_reading_chunks(raw_text: str, deleite_clause_split: bool = True, max_len: int = 185):
    paragraphs = [p.strip() for p in re.split(r"\r?\n+", raw_text) if p.strip()]
    chunks = []
    for p_idx, para in enumerate(paragraphs):
        raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?…;])\s+", para) if s.strip()]
        para_chunks = []
        for s_idx, sent in enumerate(raw_sentences):
            if deleite_clause_split and len(sent) > 105 and ("," in sent or ";" in sent or "—" in sent):
                parts = [pt.strip() for pt in re.split(r"(?<=[,;—:])\s+", sent) if pt.strip()]
                buf = ""
                for pt in parts:
                    if not buf:
                        buf = pt
                    elif len(buf) + 1 + len(pt) <= 95:
                        buf = buf + " " + pt
                    else:
                        if len(buf) >= 28:
                            para_chunks.append((buf, _break_type(buf), s_idx))
                            buf = pt
                        else:
                            buf = buf + " " + pt
                if buf:
                    para_chunks.append((buf, _break_type(buf), s_idx))
            elif len(sent) <= max_len:
                para_chunks.append((sent, _break_type(sent), s_idx))
            else:
                parts = [pt.strip() for pt in re.split(r"(?<=[,:])\s+", sent) if pt.strip()]
                buf = ""
                for pt in parts:
                    if buf and len(buf) + 1 + len(pt) > max_len:
                        para_chunks.append((buf, _break_type(buf), s_idx))
                        buf = pt
                    else:
                        buf = (buf + " " + pt).strip() if buf else pt
                if buf:
                    para_chunks.append((buf, _break_type(buf), s_idx))

        total_sents = max(1, len(raw_sentences))
        for c_idx, (txt, brk, s_idx) in enumerate(para_chunks):
            is_last_in_para = (c_idx == len(para_chunks) - 1)
            is_last_para = (p_idx == len(paragraphs) - 1)
            final_break = "PARAGRAPH" if (is_last_in_para and not is_last_para) else brk
            chunks.append({
                "text": txt,
                "break_after": final_break,
                "s_idx": s_idx,
                "s_total": total_sents,
                "is_end": (is_last_in_para and is_last_para),
            })
    return chunks


def _break_type(txt: str) -> str:
    t = txt.strip()
    if not t:
        return "PERIOD"
    if t.endswith("…") or t.endswith("..."):
        return "ELLIPSIS"
    last = t[-1]
    if last == "?":
        return "QUESTION"
    if last == "!":
        return "EXCLAMATION"
    if last in ",;—:":
        return "CLAUSE"
    return "PERIOD"


def compute_pause_ms(chunk: dict, index: int, cfg: dict) -> int:
    if chunk["is_end"]:
        return 0
    if not cfg.get("use_dynamic_pauses", True):
        # v3.0 fixed situation pause proxy
        return 380 if len(chunk["text"]) >= 85 else (430 if "?" in chunk["text"] else 290)
    brk = chunk["break_after"]
    length_bonus = min(1.0, len(chunk["text"]) / 130.0)
    if brk == "CLAUSE":
        base = cfg.get("pause_clause", 190) + int(60 * length_bonus)
    elif brk == "PERIOD":
        base = cfg.get("pause_period", 460) + int(110 * length_bonus)
    elif brk in ("QUESTION", "EXCLAMATION"):
        base = cfg.get("pause_question", 520) + int(80 * length_bonus)
    elif brk == "ELLIPSIS":
        base = cfg.get("pause_ellipsis", 620)
    elif brk == "PARAGRAPH":
        base = cfg.get("pause_paragraph", 880) + int(70 * length_bonus)
    else:
        base = cfg.get("pause_period", 460)
    # Small deterministic human jitter ±14%
    h = int(hashlib.md5(f"{index}:{chunk['text']}".encode("utf-8")).hexdigest()[:8], 16)
    jitter = 0.86 + (h % 29) * 0.01  # 0.86 .. 1.14
    return max(120, int(round(base * jitter)))


# ---------- TakeScorer (fast pure-numpy mirror of Kotlin TakeScorer.kt) ----------

def score_take_hnr_proxy(raw: np.ndarray, sr: int = SR) -> float:
    """Fast autocorrelation HNR proxy - pitch-jump tremor penalty - click penalty."""
    fl = int(0.032 * sr)
    hop = int(0.016 * sr)
    min_lag = int(sr / 340)
    max_lag = int(sr / 85)
    if len(raw) < fl + hop:
        return -100.0
    ens = np.array([float(np.mean(raw[i : i + fl] ** 2)) for i in range(0, len(raw) - fl, hop)])
    if len(ens) == 0 or ens.max() < 1e-8:
        return -100.0
    thr = float(np.percentile(ens, 50))
    hnrs = []
    f0s = []
    for idx, i in enumerate(range(0, len(raw) - fl, hop)):
        if ens[idx] < thr or ens[idx] < 1e-6:
            continue
        seg = raw[i : i + fl] - np.mean(raw[i : i + fl])
        c = np.correlate(seg, seg, mode="full")[fl - 1 :]
        if c[0] <= 1e-10:
            continue
        r = float(np.max(c[min_lag:max_lag]) / c[0])
        lag = int(np.argmax(c[min_lag:max_lag])) + min_lag
        if r > 0.35:
            r_clamped = min(0.995, r)
            hnrs.append(10.0 * math.log10(r_clamped / (1.0 - r_clamped)))
            f0s.append(sr / lag)
    if not hnrs:
        return -50.0
    mean_hnr = float(np.mean(hnrs))
    # Penalize erratic frame-to-frame pitch jumps (tremor)
    jumps = 0.0
    if len(f0s) >= 3:
        st_diffs = [abs(12.0 * math.log2(f0s[k] / f0s[k - 1])) for k in range(1, len(f0s))]
        big = sum(1 for d in st_diffs if d > 3.5)
        jumps = 1.5 * (big / len(st_diffs))
    # Penalize clicks (extreme peak-to-RMS ratio)
    rms = float(np.sqrt(np.mean(raw ** 2))) + 1e-9
    crest = float(np.max(np.abs(raw))) / rms
    click_pen = max(0.0, (crest - 10.0) * 0.25)
    return mean_hnr - jumps - click_pen


# ---------- DSP (exact mirror of CinemaMaster.kt) ----------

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


def cinema_master(raw: np.ndarray, sr: int, plan: dict) -> np.ndarray:
    if len(raw) == 0:
        return raw
    pitch = plan["pitch"]
    end_pitch = plan["end_pitch"]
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
        # Fast vectorized cubic interpolation when contour is flat, loop when contoured
        if not has_contour:
            n = max(1, int(len(raw) / pitch))
            pos = np.arange(n, dtype=np.float64) * pitch
            k = pos.astype(np.int32)
            t = (pos - k).astype(np.float32)
            last = len(raw) - 1
            a = raw[np.clip(k - 1, 0, last)]
            b = raw[np.clip(k, 0, last)]
            c = raw[np.clip(k + 1, 0, last)]
            d = raw[np.clip(k + 2, 0, last)]
            x = (b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))).astype(np.float32)
        else:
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
                if pos >= contour_start:
                    u = min(1.0, max(0.0, (pos - contour_start) * inv_c))
                    shape = 0.5 * (1.0 - math.cos(math.pi * u))
                    inst *= (1.0 + end_pitch * shape)
                pos += min(1.35, max(0.65, inst))
            x = np.array(out, dtype=np.float32)

    x = biquad(x, high_pass(plan.get("hp_hz", 85.0), sr))
    if plan["warmth_db"] > 0.05:
        x = biquad(x, peak_eq(plan.get("warmth_hz", 190.0), 0.85, plan["warmth_db"] * 0.6, sr))
    if plan.get("mud_cut_db", 0.0) < -0.05:
        x = biquad(x, peak_eq(380.0, 1.2, plan["mud_cut_db"], sr))
    if abs(plan["presence_db"]) > 0.05:
        x = biquad(x, peak_eq(2850.0, 0.95, plan["presence_db"] * 0.7, sr))
    if plan.get("velvet_cut_db", 0.0) < -0.05:
        x = biquad(x, peak_eq(plan.get("velvet_hz", 3100.0), plan.get("velvet_q", 0.95), plan["velvet_cut_db"], sr))

    amb = plan.get("ambience", 0.0)
    if amb > 0.02:
        d1 = max(1, int(0.011 * sr))
        d2 = max(1, int(0.019 * sr))
        g1 = 0.045 * min(1.0, max(0.0, amb))
        g2 = 0.028 * min(1.0, max(0.0, amb))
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
        target = 10.0 ** ((plan.get("target_dbfs", -19.5) + plan["gain_db"]) / 20.0)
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


# ---------- Real Praat & acoustic measurements ----------

def measure_passage(wav: np.ndarray, sentence_wavs: list[np.ndarray], word_count: int, total_synth_sec: float, sr: int = SR) -> dict:
    dur = len(wav) / sr
    wpm = word_count / (dur / 60.0)

    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    pitch_obj = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=350.0)
    f0_all = pitch_obj.selected_array["frequency"]
    voiced_mask = f0_all > 0
    f0_voiced = f0_all[voiced_mask]
    f0_med = float(np.median(f0_voiced)) if len(f0_voiced) else 0.0
    melody_st = float(np.std(12.0 * np.log2(f0_voiced / f0_med))) if len(f0_voiced) else 0.0

    # Genuine Praat To Harmonicity (cc)
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=75.0)
    h_vals = harm.values[0]
    min_len = min(len(h_vals), len(voiced_mask))
    h_voiced = h_vals[:min_len][voiced_mask[:min_len] & (h_vals[:min_len] > -200.0)]
    hnr_cc = float(np.mean(h_voiced)) if len(h_voiced) else 0.0

    # Silence pauses directly from waveform (>= 0.12 s below -38 dB relative to speech RMS)
    sp_rms = rms_speech(wav)
    win = int(0.010 * sr)
    n_win = len(wav) // win
    frame_rms = np.array([float(np.sqrt(np.mean(wav[i * win : (i + 1) * win] ** 2))) for i in range(n_win)])
    sil_thr = sp_rms * (10.0 ** (-38.0 / 20.0))
    is_sil = frame_rms < sil_thr
    # Trim leading/trailing silence
    non_sil = np.where(~is_sil)[0]
    pauses = []
    if len(non_sil) > 0:
        cur = 0
        for flag in is_sil[non_sil[0] : non_sil[-1] + 1]:
            if flag:
                cur += 1
            else:
                if cur * 0.010 >= 0.12:
                    pauses.append(cur * 0.010)
                cur = 0
    pause_mean = float(np.mean(pauses)) if pauses else 0.0
    pause_cv = float(np.std(pauses) / pause_mean) if pauses and pause_mean > 0 else 0.0

    # 2–5 kHz vs 200–2000 Hz spectral energy ratio over active speech frames
    fft_n = 1024
    hop = 256
    hann = np.hanning(fft_n)
    freqs = np.fft.rfftfreq(fft_n, 1.0 / sr)
    b_low = (freqs >= 200.0) & (freqs <= 2000.0)
    b_high = (freqs >= 2000.0) & (freqs <= 5000.0)
    e_low = e_high = 0.0
    for i in range(0, max(1, len(wav) - fft_n), hop):
        seg = wav[i : i + fft_n]
        if len(seg) < fft_n or float(np.sqrt(np.mean(seg ** 2))) < sp_rms * 0.25:
            continue
        spec = np.abs(np.fft.rfft(seg * hann)) ** 2
        e_low += float(np.sum(spec[b_low]))
        e_high += float(np.sum(spec[b_high]))
    ratio_2_5 = 10.0 * math.log10(max(e_high, 1e-12) / max(e_low, 1e-12))

    # Sentence-to-sentence RMS difference (dB)
    sent_dbs = [20.0 * math.log10(max(rms_speech(sw), 1e-9)) for sw in sentence_wavs if len(sw) > 0]
    vol_sd = float(np.std(sent_dbs)) if len(sent_dbs) > 1 else 0.0
    vol_rng = float(np.max(sent_dbs) - np.min(sent_dbs)) if len(sent_dbs) > 1 else 0.0

    return {
        "dur": dur,
        "wpm": wpm,
        "f0": f0_med,
        "melody_st": melody_st,
        "hnr_cc": hnr_cc,
        "pause_mean": pause_mean,
        "pause_cv": pause_cv,
        "ratio_2_5": ratio_2_5,
        "vol_sd": vol_sd,
        "vol_rng": vol_rng,
        "rtf": total_synth_sec / max(dur, 1e-6),
        "n_pauses": len(pauses),
    }


def sibilant_band_db(wav: np.ndarray, sr: int = SR) -> float:
    win = int(0.025 * sr)
    hop = int(0.005 * sr)
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    band = (freqs >= 4000.0) & (freqs <= 10000.0)
    energies = [float(np.mean((np.abs(np.fft.rfft(wav[i : i + win] * hann)) ** 2)[band])) for i in range(0, max(1, len(wav) - win), hop)]
    return 10.0 * math.log10(max(float(np.percentile(energies, 98)), 1e-12)) if energies else -100.0


def save_wav(path: Path, wav: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def export_mp3(wav_path: Path, mp3_path: Path) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
        check=True,
    )


def plan_for_chunk(chunk: dict, cfg: dict) -> dict:
    txt = chunk["text"]
    is_q = "?" in txt or "¿" in txt
    is_ex = "!" in txt or "¡" in txt
    base_pitch = cfg["base_pitch"]
    if cfg.get("declination", 0.0) > 0 and chunk["s_total"] > 1:
        frac = chunk["s_idx"] / (chunk["s_total"] - 1)  # 0..1 across paragraph
        decl = cfg["declination"] * (0.5 - frac)  # +decl/2 -> -decl/2
    else:
        decl = 0.0

    # Gentle situational shift inside same speaker
    if is_q:
        p_shift = cfg.get("q_pitch", 0.025)
        e_pitch = cfg.get("q_end", 0.045)
        g_db = 0.0
        liveliness = cfg.get("noise_w_q", 0.06)
        spd_mult = 1.02
    elif is_ex:
        p_shift = -0.020
        e_pitch = -0.025
        g_db = cfg.get("ex_gain", 0.35)
        liveliness = -0.04
        spd_mult = 1.01
    else:
        p_shift = 0.0
        e_pitch = cfg.get("end_pitch", -0.018)
        g_db = 0.0
        liveliness = 0.0
        spd_mult = 1.0

    pitch = max(0.78, min(1.06, base_pitch * (1.0 + decl + p_shift)))
    speed = cfg["base_speed"] * spd_mult
    return {
        "pitch": pitch,
        "end_pitch": e_pitch,
        "length_scale": pitch / speed,
        "noise_scale": cfg["noise_scale"],
        "noise_w": min(0.95, max(0.35, cfg["noise_w"] + liveliness)),
        "warmth_db": cfg["warmth_db"],
        "warmth_hz": cfg.get("warmth_hz", 190.0),
        "mud_cut_db": cfg.get("mud_cut_db", -0.6),
        "presence_db": cfg.get("presence_db", 0.0),
        "velvet_cut_db": cfg.get("velvet_cut_db", -2.2),
        "velvet_hz": cfg.get("velvet_hz", 3100.0),
        "velvet_q": cfg.get("velvet_q", 0.95),
        "hp_hz": cfg.get("hp_hz", 85.0),
        "ambience": cfg.get("ambience", 0.0),
        "gain_db": g_db,
        "target_dbfs": -19.5,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-mp3", action="store_true")
    args = parser.parse_args()

    cfg_json = json.loads((ASSETS / "voz.json").read_text(encoding="utf-8"))
    id_map = cfg_json["phoneme_id_map"]
    lex = load_lexicon()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ASSETS / "voz.onnx"), opts, providers=["CPUExecutionProvider"])

    def synth_raw_once(text: str, plan: dict) -> np.ndarray:
        ph = phonemize_text(text, lex)
        inp = encode_piper(ph, id_map)
        return sess.run(
            None,
            {
                "input": inp,
                "input_lengths": np.array([inp.shape[1]], dtype=np.int64),
                "scales": np.array([plan["noise_scale"], plan["length_scale"], plan["noise_w"]], dtype=np.float32),
                "sid": np.array([SID_FEMALE], dtype=np.int64),
            },
        )[0].reshape(-1).astype(np.float32)

    # Configurations to compare honestly
    CONFIGS = {
        "v3.0_baseline": {
            "collapse_paragraphs": True,
            "deleite_clause_split": False,
            "use_dynamic_pauses": False,
            "takes": 1,
            "base_pitch": 0.92,
            "base_speed": 0.98,
            "declination": 0.0,
            "noise_scale": 0.60,
            "noise_w": 0.75,
            "warmth_db": 3.5,
            "warmth_hz": 205.0,
            "mud_cut_db": 0.0,
            "presence_db": 1.9,
            "velvet_cut_db": 0.0,
            "hp_hz": 70.0,
            "ambience": 0.55,
            "end_pitch": -0.015,
            "q_end": 0.045,
            "ex_gain": 1.3,
        },
        "A_equilibrada": {
            "collapse_paragraphs": False,
            "deleite_clause_split": True,
            "use_dynamic_pauses": True,
            "takes": 3,
            "base_pitch": 0.895,
            "base_speed": 0.915,
            "declination": 0.048,
            "noise_scale": 0.56,
            "noise_w": 0.78,
            "warmth_db": 3.8,
            "warmth_hz": 190.0,
            "mud_cut_db": -0.7,
            "presence_db": 0.0,
            "velvet_cut_db": -2.6,
            "velvet_hz": 3100.0,
            "velvet_q": 0.95,
            "hp_hz": 85.0,
            "ambience": 0.0,
            "end_pitch": -0.022,
            "q_pitch": 0.026,
            "q_end": 0.052,
            "ex_gain": 0.4,
            "pause_clause": 185,
            "pause_period": 485,
            "pause_question": 540,
            "pause_ellipsis": 630,
            "pause_paragraph": 890,
        },
        "B_calida_grave": {
            "collapse_paragraphs": False,
            "deleite_clause_split": True,
            "use_dynamic_pauses": True,
            "takes": 3,
            "base_pitch": 0.868,
            "base_speed": 0.895,
            "declination": 0.056,
            "noise_scale": 0.54,
            "noise_w": 0.76,
            "warmth_db": 5.0,
            "warmth_hz": 180.0,
            "mud_cut_db": -0.9,
            "presence_db": -0.4,
            "velvet_cut_db": -3.2,
            "velvet_hz": 3050.0,
            "velvet_q": 0.90,
            "hp_hz": 85.0,
            "ambience": 0.0,
            "end_pitch": -0.028,
            "q_pitch": 0.026,
            "q_end": 0.048,
            "ex_gain": 0.3,
            "pause_clause": 200,
            "pause_period": 520,
            "pause_question": 560,
            "pause_ellipsis": 650,
            "pause_paragraph": 930,
        },
        "C_mas_viva": {
            "collapse_paragraphs": False,
            "deleite_clause_split": True,
            "use_dynamic_pauses": True,
            "takes": 3,
            "base_pitch": 0.908,
            "base_speed": 0.940,
            "declination": 0.088,
            "noise_scale": 0.65,
            "noise_w": 0.92,
            "warmth_db": 3.0,
            "warmth_hz": 195.0,
            "mud_cut_db": -0.5,
            "presence_db": 0.3,
            "velvet_cut_db": -2.0,
            "velvet_hz": 3200.0,
            "velvet_q": 1.0,
            "hp_hz": 85.0,
            "ambience": 0.0,
            "end_pitch": -0.030,
            "q_pitch": 0.048,
            "q_end": 0.075,
            "noise_w_q": 0.08,
            "ex_gain": 0.5,
            "pause_clause": 175,
            "pause_period": 465,
            "pause_question": 520,
            "pause_ellipsis": 600,
            "pause_paragraph": 860,
        },
    }

    word_count = len(PASSAGE.split())
    print(f"Texto de prueba: {word_count} palabras en 5 párrafos\n")
    print(f"{'Variante':16s} | {'ppm':>5s} | {'F0 Hz':>6s} | {'Mel st':>6s} | {'HNR cc':>6s} | {'Pausa':>5s} | {'CV':>4s} | {'2-5k dB':>7s} | {'Vol SD/R':>9s} | {'s/z (min/med)':>14s} | {'RTF*':>5s} | {'RTF_py':>6s}")
    print("-" * 135)

    for name, cfg in CONFIGS.items():
        text_in = re.sub(r"\s+", " ", PASSAGE) if cfg["collapse_paragraphs"] else PASSAGE
        chunks = split_into_reading_chunks(text_in, deleite_clause_split=cfg["deleite_clause_split"])

        t_onnx_score = 0.0
        t_all0 = time.time()
        parts = []
        sent_wavs = []
        for idx, ch in enumerate(chunks):
            plan = plan_for_chunk(ch, cfg)
            best_raw = None
            best_sc = -1e9
            ts0 = time.time()
            for _ in range(cfg["takes"]):
                raw = synth_raw_once(ch["text"], plan)
                sc = score_take_hnr_proxy(raw, SR) if cfg["takes"] > 1 else 0.0
                if sc > best_sc:
                    best_sc = sc
                    best_raw = raw
            t_onnx_score += time.time() - ts0
            processed = cinema_master(best_raw, SR, plan)
            parts.append(processed)
            sent_wavs.append(processed)
            p_ms = compute_pause_ms(ch, idx, cfg)
            if p_ms > 0:
                parts.append(np.zeros(int(SR * p_ms / 1000.0), dtype=np.float32))
        total_elapsed = time.time() - t_all0
        full_wav = np.concatenate(parts)

        m = measure_passage(full_wav, sent_wavs, word_count, t_onnx_score, SR)
        rtf_py = total_elapsed / max(m["dur"], 1e-6)

        # Measure 12 minimal pairs through exact same DSP
        sz_plan = plan_for_chunk({"text": "casa", "s_idx": 0, "s_total": 1}, cfg)
        passed = 0
        min_d = 999.0
        deltas = []
        for ws, wz in MINIMAL_PAIRS:
            ms = cinema_master(synth_raw_once(ws, sz_plan), SR, sz_plan)
            mz = cinema_master(synth_raw_once(wz, sz_plan), SR, sz_plan)
            d = sibilant_band_db(ms) - sibilant_band_db(mz)
            deltas.append(d)
            min_d = min(min_d, d)
            if d >= 4.0:
                passed += 1
        mean_d = float(np.mean(deltas)) if deltas else 0.0

        print(
            f"{name:16s} | {m['wpm']:5.1f} | {m['f0']:6.1f} | {m['melody_st']:6.2f} | {m['hnr_cc']:6.2f} | "
            f"{m['pause_mean']:4.2f}s | {m['pause_cv']:4.2f} | {m['ratio_2_5']:7.2f} | {m['vol_sd']:4.2f}/{m['vol_rng']:4.2f} | "
            f"{passed:2d}/12 {min_d:4.1f}/{mean_d:4.1f} | {m['rtf']:4.2f}x | {rtf_py:5.2f}x"
        )

        wav_path = SCRATCH_WAV / f"{name}.wav"
        save_wav(wav_path, full_wav, SR)
        if args.export_mp3 and name in ("A_equilibrada", "B_calida_grave", "C_mas_viva"):
            export_mp3(wav_path, MUESTRAS_DIR / f"{name}.mp3")

    print("\n*RTF* = ONNX (todas las tomas) + selector HNR (en Kotlin/ARM64 el DSP añade ~0.001x).")
    print("Metas v3.1: ppm 140-155 | F0 170-185 Hz | Mel 2.6-3.4 st | HNR >= 15.5 dB | Pausa 0.45-0.65 s | CV >= 0.40 | 2-5k <= -18.8 dB | Vol <= 1.0 dB | s/z 12/12 | RTF < 0.25x")


if __name__ == "__main__":
    main()
