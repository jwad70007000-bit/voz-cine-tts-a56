#!/usr/bin/env python3
"""Acoustic benchmark & calibration for Voz Cine TTS v3.1 (VOZ DELEITE — B2_afinada).

Uses genuine Praat measurements via praat-parselmouth + optional faster-whisper ASR:
- Median F0 (Hz), melody SD (st), AND per-chunk minimum / tail minimum F0 (Hz)
- HNR (dB) from Praat `To Harmonicity (cc)` on voiced frames
- Speaking rate (wpm), mean pause (s) & pause CV from waveform silence (>= 0.12 s)
- 2–5 kHz vs 200–2000 Hz spectral ratio (dB) and 300–500 Hz boxiness check
- Sentence-to-sentence RMS spread (SD & range, dB)
- Real s/z acoustic separation across 12 Castilian minimal pairs (4–10 kHz, dB)
- CPU RTF (ONNX takes + TakeScorer vs pure-Python DSP)
- Optional faster-whisper ASR word-level diff (checking every word, e.g. 'descansaba')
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
from difflib import SequenceMatcher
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

OOV_FALLBACK = {
    "abrasar": "aβɾasˈaɾ",
    "abrazar": "aβɾaθˈaɾ",
    "faroles": "faɾˈoles",
    "hallazgos": "aʎˈaθɣos",
    "respiró": "respiɾˈo",
    "escuchó": "ˌeskutʃˈo",
    "empezaban": "empeθˈaβan",
    "empezó": "empeθˈo",
    "detenernos": "detenˈeɾnos",
    "regresaba": "reɣɾesˈaβa",
    "protegida": "pɾotexˈiða",
    "cuántas": "kwˈantas",
    "arrastraba": "arastɾˈaβa",
    "cerró": "θerˈo",
    "descansaba": "deskansˈaβa",  # fallback only if not in diccionario.bin
    "guardaba": "ɡwaɾðˈaβa",
    "abuelo": "aβwˈelo",
    "contaba": "kontˈaβa",
    "reciente": "reθjˈente",
    "abrió": "aβɾjˈo",
    "apreciaba": "apɾeθjˈaβa",
}

SPANISH_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en",
    "con", "sin", "por", "para", "que", "y", "e", "o", "u", "a", "al", "su",
    "sus", "mi", "mis", "tu", "tus", "se", "lo", "le", "les", "me", "te", "nos",
    "es", "son", "era", "eran", "fue", "más", "muy", "pero", "sino", "como",
    "sobre", "entre", "bajo", "hasta", "desde", "durante", "hacia", "ante",
    "toda", "todo", "todos", "todas", "aquella", "aquel", "este", "esta",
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


def phonemize_text(text: str, lex: dict[str, str], strip_secondary_stress_words: set[str] | None = None) -> str:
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
        if strip_secondary_stress_words and lw in strip_secondary_stress_words:
            w = w.replace("ˌ", "")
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


def count_phonemes(ph: str) -> int:
    return sum(1 for c in ph if not c.isspace() and c not in ",.;:!?…")


def encode_piper(phonemes: str, id_map: dict[str, list[int]]) -> np.ndarray:
    seq = list(id_map["^"]) + list(id_map["_"])
    for c in phonemes:
        if c == "ˌ":
            continue
        if c in id_map:
            seq.extend(id_map[c])
            seq.extend(id_map["_"])
    seq.extend(id_map["$"])
    return np.array([seq], dtype=np.int64)


def find_focus_positions(text: str) -> list[float]:
    """Deterministic focus-word positions [0.15..0.80] for smooth intra-phrase prosody."""
    n = max(1, len(text))
    candidates = []
    for m in re.finditer(r"[^\W\d_]+", text, flags=re.UNICODE):
        word = m.group(0).lower()
        if word in SPANISH_STOPWORDS or len(word) < 4:
            continue
        pos = ((m.start() + m.end()) * 0.5) / n
        if 0.15 <= pos <= 0.80:
            # Prefer longer lexical words slightly closer to the middle of the clause
            salience = len(word) - 1.2 * abs(pos - 0.52)
            candidates.append((salience, pos))
    if not candidates:
        return [0.48] if len(text) >= 18 else []
    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen = []
    for _, pos in candidates:
        if all(abs(pos - c) >= 0.30 for c in chosen):
            chosen.append(pos)
            if len(chosen) >= 2:
                break
    return sorted(chosen)


# ---------- Structured chunker (exact mirror of Kotlin SpanishTextNormalizer.splitIntoReadingChunks) ----------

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


def compute_pause_ms(chunk: dict, index: int, cfg: dict) -> int:
    if chunk["is_end"]:
        return 0
    pad_comp = 2 * int(cfg.get("pad_ms", 0))  # compensate for 60ms start + 60ms end padding
    if not cfg.get("use_dynamic_pauses", True):
        base = 380 if len(chunk["text"]) >= 85 else (430 if "?" in chunk["text"] else 290)
        return max(40, base - pad_comp)
    brk = chunk["break_after"]
    length_bonus = min(1.0, len(chunk["text"]) / 130.0)
    if brk == "CLAUSE":
        base = cfg.get("pause_clause", 190) + int(60 * length_bonus)
    elif brk == "PERIOD":
        base = cfg.get("pause_period", 495) + int(110 * length_bonus)
    elif brk in ("QUESTION", "EXCLAMATION"):
        base = cfg.get("pause_question", 545) + int(80 * length_bonus)
    elif brk == "ELLIPSIS":
        base = cfg.get("pause_ellipsis", 640)
    elif brk == "PARAGRAPH":
        base = cfg.get("pause_paragraph", 910) + int(70 * length_bonus)
    else:
        base = cfg.get("pause_period", 495)
    h = int(hashlib.md5(f"{index}:{chunk['text']}".encode("utf-8")).hexdigest()[:8], 16)
    jitter = 0.86 + (h % 29) * 0.01
    target_total = max(160, int(round(base * jitter)))
    return max(40, target_total - pad_comp)


# ---------- Median-smoothed pitch estimator (mirror of Kotlin TakeScorer / CinemaMaster) ----------

def _median3(arr: list[float]) -> list[float]:
    if len(arr) < 3:
        return arr[:]
    out = [arr[0]]
    for i in range(1, len(arr) - 1):
        out.append(sorted((arr[i - 1], arr[i], arr[i + 1]))[1])
    out.append(arr[-1])
    return out


def estimate_active_bounds(raw: np.ndarray, sr: int) -> tuple[int, int]:
    if len(raw) == 0:
        return 0, 0
    win = max(16, int(0.010 * sr))
    n_win = len(raw) // win
    if n_win == 0:
        return 0, len(raw) - 1
    ens = np.array([float(np.mean(raw[i * win : (i + 1) * win] ** 2)) for i in range(n_win)])
    mx = float(ens.max())
    if mx <= 1e-10:
        return 0, 0
    active = np.where(ens > mx * 0.002)[0]
    if len(active) == 0:
        return 0, 0
    return int(active[0] * win), min(len(raw) - 1, int((active[-1] + 1) * win))


def estimate_tail_min_f0(raw: np.ndarray, sr: int, pitch_mult: float, tail_sec: float = 0.40) -> float:
    """Estimate minimum smoothed voiced F0 in the last tail_sec of active speech (post-pitch_mult)."""
    a_start, a_end = estimate_active_bounds(raw, sr)
    if a_end <= a_start + int(0.06 * sr):
        return 0.0
    seg_start = max(a_start, a_end - int(tail_sec * sr))
    fl = max(64, int(0.032 * sr))
    hop = max(32, int(0.010 * sr))
    min_lag = max(1, int(sr / 340.0))
    max_lag = min(fl - 1, int(sr / 75.0))
    sp_rms = rms_speech(raw[a_start : a_end + 1])
    thr = (sp_rms * 0.08) ** 2
    f0s = []
    for i in range(seg_start, max(seg_start + 1, a_end - fl), hop):
        seg = raw[i : i + fl]
        if len(seg) < fl or float(np.mean(seg ** 2)) < thr:
            continue
        seg = seg - np.mean(seg)
        c = np.correlate(seg, seg, mode="full")[fl - 1 :]
        if c[0] <= 1e-10:
            continue
        r_slice = c[min_lag:max_lag] / c[0]
        idx = int(np.argmax(r_slice))
        r = float(r_slice[idx])
        if r > 0.35:
            lag = idx + min_lag
            f0s.append((sr / lag) * pitch_mult)
    if not f0s:
        return 0.0
    sm = _median3(f0s)
    return float(min(sm))


# ---------- TakeScorer (exact mirror of Kotlin TakeScorer.kt) ----------

def score_take(
    raw: np.ndarray,
    sr: int = SR,
    phoneme_count: int = 0,
    target_pitch: float = 1.0,
    length_scale: float = 1.0,
) -> float:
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
    f0_positions = []
    n_frames = len(ens)
    for idx, i in enumerate(range(0, len(raw) - fl, hop)):
        if ens[idx] < thr or ens[idx] < 1e-6:
            continue
        seg = raw[i : i + fl] - np.mean(raw[i : i + fl])
        c = np.correlate(seg, seg, mode="full")[fl - 1 :]
        if c[0] <= 1e-10:
            continue
        r_slice = c[min_lag:max_lag] / c[0]
        lag_off = int(np.argmax(r_slice))
        r = float(r_slice[lag_off])
        if r > 0.35:
            r_clamped = min(0.995, r)
            hnrs.append(10.0 * math.log10(r_clamped / (1.0 - r_clamped)))
            f0s.append((sr / (lag_off + min_lag)) * target_pitch)
            f0_positions.append(idx / max(1, n_frames - 1))
    if not hnrs:
        return -50.0

    mean_hnr = float(np.mean(hnrs))

    # Tremor penalty (erratic jumps)
    jumps = 0.0
    if len(f0s) >= 3:
        st_diffs = [abs(12.0 * math.log2(f0s[k] / f0s[k - 1])) for k in range(1, len(f0s))]
        big = sum(1 for d in st_diffs if d > 3.5)
        jumps = 1.5 * (big / len(st_diffs))

    # Click penalty
    rms_all = float(np.sqrt(np.mean(raw ** 2))) + 1e-9
    crest = float(np.max(np.abs(raw))) / rms_all
    click_pen = max(0.0, (crest - 10.0) * 0.25)

    # 1. Active duration check: reject takes too short for their phoneme count (swallowed syllables!)
    a_start, a_end = estimate_active_bounds(raw, sr)
    active_sec = max(0.0, (a_end - a_start) / sr)
    dur_pen = 0.0
    if phoneme_count >= 8:
        min_expected = phoneme_count * 0.038 * length_scale
        if active_sec < min_expected:
            dur_pen = 30.0 + 50.0 * (min_expected - active_sec)

    # 2. Final-syllable health check
    tail_len = int(0.200 * sr)
    tail_seg = raw[max(a_start, a_end - tail_len) : a_end + 1]
    sp_rms = rms_speech(raw[a_start : a_end + 1]) + 1e-9
    tail_rms = float(np.sqrt(np.mean(tail_seg ** 2))) if len(tail_seg) else 0.0
    tail_ratio = tail_rms / sp_rms
    tail_pen = 12.0 * (0.14 - tail_ratio) / 0.14 if tail_ratio < 0.14 else 0.0

    # 3. Tail F0 floor check (reject creaky/male-like phrase endings below 143 Hz)
    f0_sm = _median3(f0s)
    tail_f0s = [f for f, p in zip(f0_sm, f0_positions) if p >= 0.65]
    tail_f0_pen = 0.0
    if tail_f0s:
        t_min = min(tail_f0s)
        if t_min < 143.0:
            tail_f0_pen = 1.5 * (143.0 - t_min)

    # 4. Gentle reward for lively natural internal melody (avoid flat takes)
    mel_bonus = 0.0
    if len(f0_sm) >= 5:
        med = float(np.median(f0_sm))
        mel_st = float(np.std(12.0 * np.log2(np.array(f0_sm) / med)))
        mel_bonus = 1.2 * min(mel_st, 3.2) - 0.8 * max(0.0, mel_st - 3.6)

    return mean_hnr - jumps - click_pen - dur_pen - tail_pen - tail_f0_pen + mel_bonus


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
    if len(x) == 0:
        return 0.0
    peak = float(np.max(np.abs(x)))
    gate = peak * 0.03
    sel = x[np.abs(x) > gate]
    return float(np.sqrt(np.mean(sel ** 2))) if len(sel) else 0.0


def apply_focus_emphasis(x: np.ndarray, sr: int, focus_positions: list[float], boost_db: float) -> None:
    if not focus_positions or boost_db <= 0.05 or len(x) < sr // 10:
        return
    a_start, a_end = estimate_active_bounds(x, sr)
    span = a_end - a_start
    if span < int(0.25 * sr):
        return
    half_w = int(0.130 * sr)  # ~260 ms total width
    peak_gain = 10.0 ** (boost_db / 20.0) - 1.0
    for fpos in focus_positions:
        center = a_start + int(span * fpos)
        lo = max(0, center - half_w)
        hi = min(len(x), center + half_w)
        if hi <= lo:
            continue
        u = np.linspace(-1.0, 1.0, hi - lo, dtype=np.float32)
        bell = 0.5 * (1.0 + np.cos(np.pi * u))
        x[lo:hi] *= (1.0 + peak_gain * bell)


def gated_dynamics(x: np.ndarray, sr: int) -> None:
    """Protect unstressed/final syllables smoothly WITHOUT rippling HNR or lifting silent tails."""
    rms = rms_speech(x)
    if rms <= 1e-5:
        return
    thr_hi = rms * 1.35
    thr_weak_lo = rms * 0.10
    thr_weak_hi = rms * 0.50
    thr_noise = rms * 0.030
    att_sq = math.exp(-1.0 / (0.018 * sr))
    rel_sq = math.exp(-1.0 / (0.090 * sr))
    g_alpha = math.exp(-1.0 / (0.025 * sr))
    env_sq = 0.0
    g_smooth = 1.0
    for i in range(len(x)):
        a = abs(float(x[i]))
        a_sq = a * a
        env_sq = att_sq * env_sq + (1.0 - att_sq) * a_sq if a_sq > env_sq else rel_sq * env_sq + (1.0 - rel_sq) * a_sq
        env = math.sqrt(env_sq)
        if env > thr_hi:
            target_gain = (thr_hi / env) ** 0.44
        elif thr_weak_lo <= env <= thr_weak_hi:
            u = (env - thr_weak_lo) / (thr_weak_hi - thr_weak_lo)
            target_gain = 1.0 + 0.28 * math.sin(math.pi * u)
        elif env < thr_noise:
            ratio = min(1.0, max(0.0, env / max(thr_noise, 1e-9)))
            target_gain = max(0.35, ratio ** 0.50)
        else:
            target_gain = 1.0
        g_smooth = g_alpha * g_smooth + (1.0 - g_alpha) * target_gain
        x[i] *= g_smooth


def cinema_master(raw: np.ndarray, sr: int, plan: dict) -> np.ndarray:
    if len(raw) == 0:
        return raw
    base_pitch = plan["pitch"]
    end_pitch = plan["end_pitch"]
    focus_positions = plan.get("focus_positions", [])
    focus_lift = plan.get("focus_pitch_lift", 0.0)
    min_tail_f0 = plan.get("min_tail_f0_hz", 0.0)

    # Compute protective tail F0 floor lift before resampling
    tail_lift = 1.0
    if min_tail_f0 > 0.0:
        est_tail = estimate_tail_min_f0(raw, sr, base_pitch)
        if 85.0 < est_tail < min_tail_f0:
            tail_lift = min(1.16, (min_tail_f0 + 3.0) / est_tail)

    a_start, a_end = estimate_active_bounds(raw, sr)
    span = max(1, a_end - a_start)
    contour_len = max(1, int(0.30 * sr))
    contour_start = max(a_start, a_end - contour_len)
    has_tail_mod = (abs(end_pitch) >= 0.004 or tail_lift > 1.004) and a_end > contour_start + sr // 50
    has_focus_mod = bool(focus_positions) and focus_lift >= 0.004 and span >= int(0.25 * sr)

    if abs(base_pitch - 1.0) < 0.003 and not has_tail_mod and not has_focus_mod:
        x = raw.copy()
    else:
        inv_c = 1.0 / max(1, a_end - contour_start)
        half_fw = 0.140 * sr
        f_centers = [a_start + span * fp for fp in focus_positions] if has_focus_mod else []
        out = []
        pos = 0.0
        last = len(raw) - 1
        while pos < len(raw) - 1:
            k = int(pos)
            t = pos - k
            a = float(raw[max(0, min(last, k - 1))])
            b = float(raw[max(0, min(last, k))])
            c = float(raw[max(0, min(last, k + 1))])
            d = float(raw[max(0, min(last, k + 2))])
            out.append(b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a))))
            inst = base_pitch
            if f_centers:
                f_add = 0.0
                for fc in f_centers:
                    dist = abs(pos - fc)
                    if dist < half_fw:
                        f_add = max(f_add, 0.5 * (1.0 + math.cos(math.pi * dist / half_fw)))
                inst *= (1.0 + focus_lift * f_add)
            if has_tail_mod and pos >= contour_start:
                u = min(1.0, max(0.0, (pos - contour_start) * inv_c))
                shape = 0.5 * (1.0 - math.cos(math.pi * u))
                inst *= (1.0 + end_pitch * shape) * (1.0 + (tail_lift - 1.0) * shape)
            pos += min(1.25, max(0.80, inst))
        x = np.array(out, dtype=np.float32)

    # 3 ms raw-edge de-click taper BEFORE padding
    declick = min(max(1, int(0.003 * sr)), len(x) // 4)
    if declick > 0:
        r3 = np.linspace(0.0, 1.0, declick, dtype=np.float32)
        x[:declick] *= r3
        x[-declick:] *= r3[::-1]

    # 60 ms safety margin at start and end BEFORE filters & outer fade
    pad_n = int(plan.get("pad_ms", 0) * sr / 1000.0)
    if pad_n > 0:
        x = np.pad(x, (pad_n, pad_n), mode="constant")

    # Clean, dry, close-mic EQ (NO studio ambience anywhere!)
    x = biquad(x, high_pass(plan.get("hp_hz", 90.0), sr))
    if plan["warmth_db"] > 0.05:
        x = biquad(x, peak_eq(plan.get("warmth_hz", 180.0), plan.get("warmth_q", 1.1), plan["warmth_db"], sr))
    if plan.get("mud_cut_db", 0.0) < -0.05:
        x = biquad(x, peak_eq(plan.get("mud_hz", 400.0), plan.get("mud_q", 1.0), plan["mud_cut_db"], sr))
    if abs(plan["presence_db"]) > 0.05:
        x = biquad(x, peak_eq(2850.0, 0.95, plan["presence_db"] * 0.7, sr))
    if plan.get("velvet_cut_db", 0.0) < -0.05:
        vel_db = max(-1.0, plan["velvet_cut_db"])  # hard cap: never cut more than -1.0 dB
        x = biquad(x, peak_eq(plan.get("velvet_hz", 3150.0), plan.get("velvet_q", 1.0), vel_db, sr))

    # Gentle focus-word loudness emphasis inside the phrase
    apply_focus_emphasis(x, sr, focus_positions, plan.get("focus_boost_db", 0.0))

    # Speech-gated dynamics (protects weak/final syllables, never lifts silent tails)
    if plan.get("use_gated_dynamics", True):
        gated_dynamics(x, sr)
    else:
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

    # Consistent loudness leveling with soft ceiling
    rms = rms_speech(x)
    if rms > 1e-5:
        target = 10.0 ** ((plan.get("target_dbfs", -19.0) + plan["gain_db"]) / 20.0)
        g = min(12.0, target / rms)
        scaled = x * g
        a = np.abs(scaled)
        x = np.where(a <= 0.80, scaled, np.sign(scaled) * (0.80 + 0.18 * (1.0 - np.exp(-(a - 0.80) / 0.18))))

    # Outer 15 ms fade strictly inside the 60 ms margin
    fade_n = min(max(1, int(0.015 * sr)), len(x) // 4)
    if fade_n > 0:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        x[:fade_n] *= ramp
        x[-fade_n:] *= ramp[::-1]
    return x.astype(np.float32)


# ---------- Praat & acoustic measurements ----------

def measure_passage(wav: np.ndarray, sentence_wavs: list[np.ndarray], sentence_texts: list[str], word_count: int, total_synth_sec: float, sr: int = SR) -> dict:
    dur = len(wav) / sr
    wpm = word_count / (dur / 60.0)

    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    pitch_obj = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=350.0)
    f0_all = pitch_obj.selected_array["frequency"]
    voiced_mask = f0_all > 0
    f0_voiced = f0_all[voiced_mask]
    f0_med = float(np.median(f0_voiced)) if len(f0_voiced) else 0.0
    melody_st = float(np.std(12.0 * np.log2(f0_voiced / f0_med))) if len(f0_voiced) else 0.0

    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=65.0)
    h_vals = harm.values[0]
    min_len = min(len(h_vals), len(voiced_mask))
    h_voiced = h_vals[:min_len][voiced_mask[:min_len] & (h_vals[:min_len] > -200.0)]
    hnr_cc = float(np.mean(h_voiced)) if len(h_voiced) else 0.0

    sp_rms = rms_speech(wav)
    win = int(0.010 * sr)
    n_win = len(wav) // win
    frame_rms = np.array([float(np.sqrt(np.mean(wav[i * win : (i + 1) * win] ** 2))) for i in range(n_win)])
    sil_thr = sp_rms * (10.0 ** (-38.0 / 20.0))
    is_sil = frame_rms < sil_thr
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

    # Spectral bands
    fft_n = 1024
    hann = np.hanning(fft_n)
    freqs = np.fft.rfftfreq(fft_n, 1.0 / sr)
    b_low = (freqs >= 200.0) & (freqs <= 2000.0)
    b_high = (freqs >= 2000.0) & (freqs <= 5000.0)
    b_box = (freqs >= 300.0) & (freqs <= 500.0)
    b_mid = (freqs >= 500.0) & (freqs <= 1000.0)
    e_low = e_high = e_box = e_mid = 0.0
    for i in range(0, max(1, len(wav) - fft_n), 256):
        seg = wav[i : i + fft_n]
        if len(seg) < fft_n or float(np.sqrt(np.mean(seg ** 2))) < sp_rms * 0.25:
            continue
        spec = np.abs(np.fft.rfft(seg * hann)) ** 2
        e_low += float(np.sum(spec[b_low]))
        e_high += float(np.sum(spec[b_high]))
        e_box += float(np.sum(spec[b_box]))
        e_mid += float(np.sum(spec[b_mid]))
    ratio_2_5 = 10.0 * math.log10(max(e_high, 1e-12) / max(e_low, 1e-12))
    ratio_box = 10.0 * math.log10(max(e_box, 1e-12) / max(e_mid, 1e-12))

    # Per-sentence F0 & loudness
    sent_dbs = []
    sent_stats = []
    for sw, txt in zip(sentence_wavs, sentence_texts):
        if len(sw) == 0:
            continue
        sent_dbs.append(20.0 * math.log10(max(rms_speech(sw), 1e-9)))
        s_snd = parselmouth.Sound(sw.astype(np.float64), sampling_frequency=sr)
        sp = s_snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=350.0).selected_array["frequency"]
        sv = sp[sp > 0]
        if len(sv) > 0:
            sv_tail = sv[int(len(sv) * 0.70):] if len(sv) > 6 else sv
            sent_stats.append({
                "text": txt[:52],
                "min": float(sv.min()),
                "p05": float(np.percentile(sv, 5)),
                "tail_min": float(sv_tail.min()),
                "med": float(np.median(sv)),
            })
    vol_sd = float(np.std(sent_dbs)) if len(sent_dbs) > 1 else 0.0
    vol_rng = float(np.max(sent_dbs) - np.min(sent_dbs)) if len(sent_dbs) > 1 else 0.0

    return {
        "dur": dur,
        "wpm": wpm,
        "f0": f0_med,
        "f0_p05": float(np.percentile(f0_voiced, 5)) if len(f0_voiced) else 0.0,
        "f0_min": float(f0_voiced.min()) if len(f0_voiced) else 0.0,
        "melody_st": melody_st,
        "hnr_cc": hnr_cc,
        "pause_mean": pause_mean,
        "pause_cv": pause_cv,
        "ratio_2_5": ratio_2_5,
        "ratio_box": ratio_box,
        "vol_sd": vol_sd,
        "vol_rng": vol_rng,
        "rtf": total_synth_sec / max(dur, 1e-6),
        "n_pauses": len(pauses),
        "sent_stats": sent_stats,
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
        frac = chunk["s_idx"] / (chunk["s_total"] - 1)
        decl = cfg["declination"] * (0.5 - frac)
    else:
        decl = 0.0

    # Strict <= 2% max difference across situations
    if is_q:
        p_shift = cfg.get("q_pitch", 0.010)
        e_pitch = cfg.get("q_end", 0.040)
        g_db = 0.0
        spd_mult = 1.01
    elif is_ex:
        p_shift = cfg.get("ex_pitch", -0.008)
        e_pitch = 0.0
        g_db = cfg.get("ex_gain", 0.4)
        spd_mult = 1.00
    else:
        p_shift = 0.0
        e_pitch = cfg.get("end_pitch", 0.0)
        g_db = 0.0
        spd_mult = 1.0

    pitch = max(0.95, min(1.04, base_pitch * (1.0 + decl + p_shift)))
    speed = cfg["base_speed"] * spd_mult
    nw = min(0.60, max(0.45, cfg["noise_w"]))
    return {
        "pitch": pitch,
        "end_pitch": e_pitch,
        "length_scale": pitch / speed,
        "noise_scale": cfg["noise_scale"],
        "noise_w": nw,
        "warmth_db": cfg["warmth_db"],
        "warmth_hz": cfg.get("warmth_hz", 180.0),
        "warmth_q": cfg.get("warmth_q", 1.1),
        "mud_cut_db": cfg.get("mud_cut_db", -2.4),
        "mud_hz": cfg.get("mud_hz", 400.0),
        "mud_q": cfg.get("mud_q", 1.0),
        "presence_db": cfg.get("presence_db", 0.0),
        "velvet_cut_db": max(-1.0, cfg.get("velvet_cut_db", -0.9)),
        "velvet_hz": cfg.get("velvet_hz", 3150.0),
        "velvet_q": cfg.get("velvet_q", 1.0),
        "hp_hz": cfg.get("hp_hz", 90.0),
        "pad_ms": cfg.get("pad_ms", 60),
        "focus_positions": find_focus_positions(txt) if cfg.get("focus_enabled", True) else [],
        "focus_pitch_lift": cfg.get("focus_pitch_lift", 0.032),
        "focus_boost_db": cfg.get("focus_boost_db", 1.4),
        "min_tail_f0_hz": cfg.get("min_tail_f0_hz", 145.0),
        "use_gated_dynamics": cfg.get("use_gated_dynamics", True),
        "gain_db": g_db,
        "target_dbfs": -19.0,
    }


def asr_check(wav_path: Path, ref_text: str, whisper_model) -> tuple[str, list]:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(wav_path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    a16 = np.frombuffer(p.stdout, dtype=np.float32)
    segs, _ = whisper_model.transcribe(a16, language="es", beam_size=5, vad_filter=False)
    hyp_text = " ".join(s.text.strip() for s in segs)
    ref = re.findall(r"[a-záéíóúüñ]+", ref_text.lower())
    hyp = re.findall(r"[a-záéíóúüñ]+", hyp_text.lower())
    sm = SequenceMatcher(None, ref, hyp)
    diffs = [(tag, " ".join(ref[i1:i2]), " ".join(hyp[j1:j2])) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
    return hyp_text, diffs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-mp3", action="store_true")
    parser.add_argument("--asr", action="store_true")
    parser.add_argument("--strip-sec-stress", action="store_true")
    parser.add_argument("--takes", type=int, default=4)
    parser.add_argument("--noise-w", type=float, default=0.50)
    args = parser.parse_args()

    cfg_json = json.loads((ASSETS / "voz.json").read_text(encoding="utf-8"))
    id_map = cfg_json["phoneme_id_map"]
    lex = load_lexicon()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ASSETS / "voz.onnx"), opts, providers=["CPUExecutionProvider"])

    strip_words = {"descansaba"} if args.strip_sec_stress else None

    def synth_raw_once(text: str, plan: dict) -> tuple[np.ndarray, int]:
        ph = phonemize_text(text, lex, strip_secondary_stress_words=strip_words)
        inp = encode_piper(ph, id_map)
        raw = sess.run(
            None,
            {
                "input": inp,
                "input_lengths": np.array([inp.shape[1]], dtype=np.int64),
                "scales": np.array([plan["noise_scale"], plan["length_scale"], plan["noise_w"]], dtype=np.float32),
                "sid": np.array([SID_FEMALE], dtype=np.int64),
            },
        )[0].reshape(-1).astype(np.float32)
        return raw, count_phonemes(ph)

    CONFIGS = {
        "B2_afinada": {
            "collapse_paragraphs": False,
            "deleite_clause_split": True,
            "use_dynamic_pauses": True,
            "takes": args.takes,
            "base_pitch": 0.955,          # max 4.5% drop from Sharvard original
            "base_speed": 0.885,          # calmer articulation protects weak syllables (ls ~ 1.08)
            "declination": 0.012,         # smooth <= 0.6% step, no jumps
            "noise_scale": 0.58,          # lively internal intonation without slurring
            "noise_w": args.noise_w,      # 0.45..0.60 steady durations!
            "warmth_db": 2.2,
            "warmth_hz": 180.0,
            "warmth_q": 1.1,
            "mud_cut_db": -2.4,           # remove 300-500 Hz boxiness
            "mud_hz": 400.0,
            "mud_q": 1.0,
            "presence_db": 0.0,
            "velvet_cut_db": -0.9,        # capped at -1.0 dB max (close mic!)
            "velvet_hz": 3150.0,
            "velvet_q": 1.0,
            "hp_hz": 90.0,
            "pad_ms": 60,                 # 60 ms start & end margin before fade
            "focus_enabled": True,
            "focus_pitch_lift": 0.042,    # clear gentle intra-phrase melody peak (~0.7 st)
            "focus_boost_db": 1.6,        # gentle focus-word highlight
            "min_tail_f0_hz": 149.0,      # guarantee >= 140 Hz endings
            "use_gated_dynamics": True,
            "end_pitch": 0.0,             # NO artificial drop on declaratives
            "q_pitch": 0.010,             # <= 2% max diff across situations
            "q_end": 0.042,
            "ex_pitch": -0.008,
            "ex_gain": 0.4,
            "pause_clause": 190,
            "pause_period": 485,
            "pause_question": 530,
            "pause_ellipsis": 620,
            "pause_paragraph": 890,
        },
    }

    whisper_model = None
    if args.asr:
        from faster_whisper import WhisperModel
        whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

    word_count = len(PASSAGE.split())
    print(f"Texto: {word_count} palabras en 5 párrafos\n")
    print(f"{'Variante':14s} | {'ppm':>5s} | {'F0 med':>6s} | {'p05':>5s} | {'Mel st':>6s} | {'HNR cc':>6s} | {'Pausa':>5s} | {'CV':>4s} | {'2-5k':>6s} | {'Box':>6s} | {'Vol SD/R':>9s} | {'s/z (min/med)':>15s} | {'RTF*':>5s} | {'RTF_py':>6s}")
    print("-" * 145)

    for name, cfg in CONFIGS.items():
        chunks = split_into_reading_chunks(PASSAGE, deleite_clause_split=cfg["deleite_clause_split"])
        t_onnx_score = 0.0
        t_all0 = time.perf_counter()
        parts = []
        sent_wavs = []
        sent_texts = []
        for idx, ch in enumerate(chunks):
            plan = plan_for_chunk(ch, cfg)
            best_raw = None
            best_sc = -1e9
            ts0 = time.perf_counter()
            for _ in range(cfg["takes"]):
                raw, ph_n = synth_raw_once(ch["text"], plan)
                sc = score_take(raw, SR, ph_n, plan["pitch"], plan["length_scale"]) if cfg["takes"] > 1 else 0.0
                if sc > best_sc:
                    best_sc = sc
                    best_raw = raw
            t_onnx_score += time.perf_counter() - ts0
            processed = cinema_master(best_raw, SR, plan)
            parts.append(processed)
            sent_wavs.append(processed)
            sent_texts.append(ch["text"])
            p_ms = compute_pause_ms(ch, idx, cfg)
            if p_ms > 0:
                parts.append(np.zeros(int(SR * p_ms / 1000.0), dtype=np.float32))
        total_elapsed = time.perf_counter() - t_all0
        full_wav = np.concatenate(parts)

        m = measure_passage(full_wav, sent_wavs, sent_texts, word_count, t_onnx_score, SR)
        rtf_py = total_elapsed / max(m["dur"], 1e-6)

        sz_plan = plan_for_chunk({"text": "casa", "s_idx": 0, "s_total": 1}, cfg)
        passed = 0
        deltas = []
        sz_detail = []
        for ws, wz in MINIMAL_PAIRS:
            rs, _ = synth_raw_once(ws, sz_plan)
            rz, _ = synth_raw_once(wz, sz_plan)
            ms = cinema_master(rs, SR, sz_plan)
            mz = cinema_master(rz, SR, sz_plan)
            d = sibilant_band_db(ms) - sibilant_band_db(mz)
            deltas.append(d)
            sz_detail.append((ws, wz, d))
            if d >= 4.0:
                passed += 1
        min_d = min(deltas)
        mean_d = float(np.mean(deltas))

        print(
            f"{name:14s} | {m['wpm']:5.1f} | {m['f0']:6.1f} | {m['f0_p05']:5.1f} | {m['melody_st']:6.2f} | {m['hnr_cc']:6.2f} | "
            f"{m['pause_mean']:4.2f}s | {m['pause_cv']:4.2f} | {m['ratio_2_5']:6.2f} | {m['ratio_box']:+6.2f} | "
            f"{m['vol_sd']:4.2f}/{m['vol_rng']:4.2f} | {passed:2d}/12 {min_d:4.1f}/{mean_d:4.1f} | {m['rtf']:5.3f} | {rtf_py:6.3f}"
        )

        print("\nTono mínimo por frase/fragmento (Praat To Pitch 65–350 Hz):")
        below_140 = 0
        for i, st in enumerate(m["sent_stats"]):
            flag = "  <-- <140 Hz!" if st["tail_min"] < 140.0 or st["p05"] < 140.0 else ""
            if st["tail_min"] < 140.0:
                below_140 += 1
            print(f"  [{i:2d}] min={st['min']:5.1f} | p05={st['p05']:5.1f} | tail_min={st['tail_min']:5.1f} | med={st['med']:5.1f}{flag} | {st['text']}")
        print(f"Fragmentos con final (último 30% sonoro) < 140 Hz: {below_140}/{len(m['sent_stats'])}")

        print("\nDetalle 12 pares s/z:")
        for ws, wz, d in sz_detail:
            print(f"  {ws:8s}/{wz:8s}: {d:+6.2f} dB {'OK' if d >= 4.0 else 'NO'}")

        wav_path = SCRATCH_WAV / f"{name}.wav"
        save_wav(wav_path, full_wav, SR)
        if args.export_mp3:
            export_mp3(wav_path, MUESTRAS_DIR / f"{name}.mp3")
            print(f"\nExportado: {MUESTRAS_DIR / f'{name}.mp3'}")

        if whisper_model is not None:
            hyp, diffs = asr_check(wav_path, PASSAGE, whisper_model)
            print(f"\nASR Whisper (small) diferencias ({len(diffs)}):")
            for d in diffs:
                print(" ", d)
            m_desc = re.findall(r"desca\w*", hyp.lower())
            print(f"  'descansaba' oído como: {m_desc}")


if __name__ == "__main__":
    main()
