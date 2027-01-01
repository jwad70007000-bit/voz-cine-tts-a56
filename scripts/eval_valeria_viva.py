#!/usr/bin/env python3
"""Evaluación completa ANTES vs DESPUÉS para Valeria Viva.

Modos:
  --mode baseline   Replica exacta de v3.1.0 (sin ˌ, lengthScale acelerado, noise 0.58/0.48, resampling).
  --mode viva       Nueva tubería (con ˌ + excepciones, noise 0.45/0.35, TD-PSOLA, WSOLA).
  --diagnose        Diagnostica las 7 palabras difíciles + palabras del diagnóstico.
  --audit-extras    Audita extranjerismos, nombres propios, siglas, números y fechas.
  --samples         Genera V1_natural.mp3, V2_expresiva.mp3, V3_rapida_1_5x.mp3 en muestras/viva/.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import subprocess
import time
import unicodedata
import wave
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import onnxruntime as ort
import parselmouth

from eval_corpus import (
    ACRONYMS_AND_CODES,
    DIFFICULT_WORDS,
    FOREIGN_AND_PROPER_WORDS,
    MINIMAL_PAIRS,
    NUMBERS_AND_DATES,
    SAMPLE_TEXT_60S,
    SENTENCES_64,
)

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "app" / "src" / "main" / "assets" / "castellano"
MUESTRAS_VIVA = ROOT / "muestras" / "viva"
SCRATCH = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e702e626-86f0-4e7e-b570-f00100223592/scratch")
SR = 22050
SID_FEMALE = 1

STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en",
    "con", "sin", "por", "para", "que", "y", "e", "o", "u", "a", "al", "su",
    "sus", "mi", "mis", "tu", "tus", "se", "lo", "le", "les", "me", "te", "nos",
    "es", "son", "era", "eran", "fue", "más", "muy", "pero", "sino", "como",
    "sobre", "entre", "bajo", "hasta", "desde", "durante", "hacia", "ante",
    "toda", "todo", "todos", "todas", "aquella", "aquel", "este", "esta",
}

UNSTRESSED = {
    "el", "la", "los", "las", "de", "del", "al", "a", "en", "con", "por", "para", "sin", "que",
    "y", "e", "o", "u", "me", "te", "se", "le", "les", "lo", "nos", "os", "mi", "tu", "su",
    "mis", "tus", "sus", "si", "ni",
}

WH_PREFIXES = (
    "qué ", "que ", "cómo ", "como ", "dónde ", "donde ", "cuándo ", "cuando ",
    "quién ", "quien ", "quiénes ", "quienes ", "cuánto ", "cuánta ", "cuántos ", "cuántas ",
    "cuál ", "cuáles ", "por qué ", "para qué ", "a qué ", "de qué ", "en qué ", "con quién ",
    "a quién ", "a dónde ", "adónde ", "desde cuándo ", "hasta cuándo ",
)

# Overrides de pronunciación (espejo 1:1 de CastilianPhonemizer.kt en modo viva)
PRONUNCIATION_OVERRIDES: dict[str, str] = {
    "whatsapp": "ɡwatsˈap",
    "google": "ɡˈuɣel",
    "youtube": "ʝutˈub",
    "netflix": "nˈetfliks",
    "spotify": "espotifˈaɪ",
    "iphone": "ˈaɪfon",
    "android": "andɾˈoɪð",
    "bluetooth": "blutˈuθ",
    "wifi": "ɡwˈifi",
    "streaming": "estɾˈimiŋ",
    "podcast": "pˈoðkast",
    "marketing": "mˈaɾketiŋ",
    "email": "imˈeɪl",
    "software": "sˈoftweɾ",
    "hardware": "xˈaɾðweɾ",
    "smartphone": "esmˈaɾtfon",
    "app": "ˈap",
    "cloud": "klˈaʊð",
    "startup": "estaɾtˈap",
    "feedback": "fˈiðβak",
    "ranking": "rˈaŋkiŋ",
    "parking": "pˈaɾkiŋ",
    "camping": "kˈampiŋ",
    "catering": "kˈateɾiŋ",
    "running": "rˈaniŋ",
    "coaching": "kˈotʃiŋ",
    "spoiler": "espˈoɪleɾ",
    "thriller": "θɾˈileɾ",
    "trailer": "tɾˈeɪleɾ",
    "flashback": "flˈaʃβak",
    "bestseller": "bestsˈeleɾ",
    "hacker": "xˈakeɾ",
    "gamer": "ɡˈeɪmeɾ",
    "selfie": "sˈelfi",
    "weekend": "wikˈend",
    "github": "ɡitxˈab",
    "chatgpt": "tʃˌat xˈe pˈe tˈe",
    "whisper": "wˈispeɾ",
    "twitter": "twˈiteɾ",
    "instagram": "ˈinstaɣɾam",
    "facebook": "fˈeɪsβuk",
    "amazon": "ˈamaθon",
    "apple": "ˈapel",
    "microsoft": "mˈaɪkɾosoft",
    "zoom": "θˈum",
    "chat": "tʃˈat",
    "link": "lˈiŋk",
    "web": "wˈeb",
    "jazz": "ʝˈas",
    "rock": "rˈok",
    "show": "ʃˈoʊ",
    "whisky": "wˈiski",
    "sandwich": "sˈandwitʃ",
    "burger": "bˈuɾɣeɾ",
    "pizza": "pˈitsa",
    "croissant": "kɾwasˈan",
    "chef": "tʃˈef",
    "boutique": "butˈik",
    "ballet": "balˈe",
    "gourmet": "ɡuɾmˈe",
    "tour": "tˈuɾ",
    "chequin": "tʃekˈin",
    "jipjop": "xipxˈop",
    "estanbai": "estambˈaɪ",
    "hawkins": "xˈokins",
    "shakespeare": "ʃˈekspiɾ",
    "washington": "ɡwˈaʃiŋton",
    "hollywood": "xˈoliwuð",
    "cambridge": "kˈembɾitʃ",
    "oxford": "ˈoksfoɾð",
    "einstein": "ˈaɪnstaɪn",
    "turing": "tˈuɾiŋ",
    "tesla": "tˈesla",
    "samsung": "sˈamsuŋ",
    "nintendo": "nintˈendo",
    "playstation": "pleɪstˈeɪʃon",
    "volkswagen": "folksβˈaɣen",
    "mercedes": "meɾθˈeðes",
    "porsche": "pˈoɾʃe",
    "peugeot": "peʊʃˈo",
}

def load_lexicon(path: Path | None = None) -> dict[str, str]:
    p = path or (ASSETS / "diccionario.bin")
    lex = {}
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "\t" in line:
                w, ph = line.split("\t", 1)
                lex[w] = ph
    return lex


# ---------- Fonemizador espejo de CastilianPhonemizer.kt ----------

def _letters(word: str):
    out = []
    def front(ch): return ch in "eiéí"
    def vowel(ch): return ch in "aeiouáéíóúü"
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        nxt = word[i + 1] if i + 1 < n else "\0"
        nxt2 = word[i + 2] if i + 2 < n else "\0"
        start = len(out) == 0
        last = out[-1][0] if out else ""
        nasal = last in ("n", "m", "ŋ")
        closing = nxt != "\0" and not vowel(nxt) and nxt not in "lrhy"
        if ch in "aeiou":
            out.append((ch, ch, False))
        elif ch in "áàâä":
            out.append(("a", "a", ch == "á"))
        elif ch in "éèêë":
            out.append(("e", "e", ch == "é"))
        elif ch in "íìîï":
            out.append(("i", "i", ch == "í"))
        elif ch in "óòôö":
            out.append(("o", "o", ch == "ó"))
        elif ch in "úùû":
            out.append(("u", "u", ch == "ú"))
        elif ch == "ü":
            out.append(("u", "u", False))
        elif ch in "bv":
            out.append(("b" if (start or nasal or closing or i == n - 1) else "β", "\0", False))
        elif ch == "c":
            if nxt == "h":
                out.append(("tʃ", "\0", False)); i += 1
            elif front(nxt):
                out.append(("θ", "\0", False))
            else:
                out.append(("k", "\0", False))
        elif ch in "çz":
            out.append(("θ", "\0", False))
        elif ch == "d":
            out.append(("d" if (start or nasal or closing or i == n - 1) else "ð", "\0", False))
        elif ch == "f":
            out.append(("f", "\0", False))
        elif ch == "g":
            if front(nxt):
                out.append(("x", "\0", False))
            else:
                out.append(("ɡ" if (start or nasal or closing or i == n - 1) else "ɣ", "\0", False))
                if nxt == "u" and front(nxt2):
                    i += 1
        elif ch == "h":
            pass
        elif ch == "j":
            out.append(("x", "\0", False))
        elif ch == "k":
            out.append(("k", "\0", False))
        elif ch == "l":
            if nxt == "l":
                out.append(("ʎ", "\0", False)); i += 1
            else:
                out.append(("l", "\0", False))
        elif ch == "m":
            out.append(("m", "\0", False))
        elif ch == "n":
            if nxt in "bvp":
                out.append(("m", "\0", False))
            elif nxt == "g" or nxt == "j":
                out.append(("ŋ", "\0", False))
            else:
                out.append(("n", "\0", False))
        elif ch == "ñ":
            out.append(("ɲ", "\0", False))
        elif ch == "p":
            if not (nxt == "s" and start):
                out.append(("p", "\0", False))
        elif ch == "q":
            out.append(("k", "\0", False))
            if nxt == "u":
                i += 1
        elif ch == "r":
            if nxt == "r":
                out.append(("r", "\0", False)); i += 1
            elif start or last in ("n", "l", "s"):
                out.append(("r", "\0", False))
            else:
                out.append(("ɾ", "\0", False))
        elif ch == "s":
            if nxt == "h":
                out.append(("ʃ", "\0", False)); i += 1
            else:
                out.append(("s", "\0", False))
        elif ch == "t":
            out.append(("t", "\0", False))
        elif ch == "w":
            out.append(("w", "\0", False))
        elif ch == "x":
            out.append(("s" if start else "ks", "\0", False))
        elif ch == "y":
            if nxt == "\0" or not vowel(nxt):
                out.append(("i", "i", False))
            else:
                out.append(("ʝ", "\0", False))
        i += 1
    return out


def phonemize_by_rules(word: str, lex: dict[str, str], overrides: dict[str, str] | None = None) -> str:
    if len(word) > 7 and word.endswith("mente"):
        base = phonemize_word(word[:-5], lex, overrides)
        return base + "mˈente"
    units = _letters(word)
    if not any(v != "\0" for _, v, _ in units):
        return "".join(p for p, _, _ in units)
    syllables: list[list[int]] = []
    for i, (_, v, acc) in enumerate(units):
        if v == "\0":
            continue
        prev = syllables[-1][-1] if syllables else None
        joins = False
        if prev is not None and prev == i - 1:
            _, pv, pacc = units[prev]
            pstrong = pv in "aeo"
            vstrong = v in "aeo"
            closed_weak_acc = (not pstrong and pacc) or (not vstrong and acc)
            both_strong = pstrong and vstrong
            same_vowel = pv == v
            joins = not closed_weak_acc and not both_strong and not same_vowel and len(syllables[-1]) < 3
        if joins:
            syllables[-1].append(i)
        else:
            syllables.append([i])
    stressed = next((si for si, s in enumerate(syllables) if any(units[idx][2] for idx in s)), -1)
    if stressed < 0:
        if len(syllables) == 1:
            stressed = 0
        elif word[-1] in "aeiouns":
            stressed = len(syllables) - 2
        else:
            stressed = len(syllables) - 1
    rendered = [p for p, _, _ in units]
    nuclei = [0] * len(syllables)
    for si, syl in enumerate(syllables):
        nuc = next((idx for idx in syl if units[idx][2]), None)
        if nuc is None:
            nuc = next((idx for idx in syl if units[idx][1] in "aeo"), syl[-1])
        nuclei[si] = nuc
        nuc_strong = units[nuc][1] in "aeo"
        for idx in syl:
            if idx == nuc:
                continue
            v = units[idx][1]
            if idx < nuc:
                rendered[idx] = "j" if v == "i" else ("w" if v == "u" else v)
            elif nuc_strong:
                rendered[idx] = "ɪ" if v == "i" else ("ʊ" if v == "u" else v)
            else:
                rendered[idx] = v
    if word not in UNSTRESSED:
        rendered[nuclei[stressed]] = "ˈ" + rendered[nuclei[stressed]]
        if stressed >= 2:
            rendered[nuclei[0]] = "ˌ" + rendered[nuclei[0]]
    return "".join(rendered)


def phonemize_word(raw_word: str, lex: dict[str, str], overrides: dict[str, str] | None = None) -> str:
    w = raw_word.lower()
    if overrides and w in overrides:
        return overrides[w]
    if w in lex:
        return lex[w]
    return phonemize_by_rules(w, lex, overrides)


def phonemize_text(text: str, lex: dict[str, str], overrides: dict[str, str] | None = None) -> str:
    tokens = re.findall(r"[^\W\d_]+|[,.;:!?¿¡—…\"()]", text.replace("...", "…"), flags=re.UNICODE)
    out = []
    prev = ""
    need_space = False
    for tok in tokens:
        if len(tok) == 1 and tok in ",.;:!?¿¡—…\"()":
            if tok in "¿¡":
                pass
            elif tok in "—\"()":
                if out and out[-1] not in ",.;:!?¿¡—…\"()":
                    out.append(",")
                    need_space = True
            elif tok == "…":
                out.append("...")
                need_space = True
            else:
                out.append(tok)
                need_space = True
            prev = ""
            continue
        w = phonemize_word(tok, lex, overrides)
        if not w:
            continue
        if prev:
            first = next((c for c in w if c not in "ˈˌ"), "")
            if prev.endswith("n") and out and out[-1].endswith("n"):
                adapted = "m" if first in "bpm" else ("ŋ" if first == "ɡ" else "n")
                out[-1] = out[-1][:-1] + adapted
            last = prev[-1]
            after_nasal = last in ("n", "m", "ŋ")
            if w.startswith("b") and not after_nasal:
                w = "β" + w[1:]
            elif w.startswith("ɡ") and not after_nasal:
                w = "ɣ" + w[1:]
            elif w.startswith("d") and not after_nasal and last != "l":
                w = "ð" + w[1:]
        if need_space:
            out.append(" ")
        out.append(w)
        need_space = True
        prev = w
    res = "".join(out).strip().rstrip(",")
    if res and res[-1] not in ".!?;:":
        res += "."
    return res


def encode_piper(phonemes: str, id_map: dict[str, list[int]], strip_sec_stress: bool) -> np.ndarray:
    seq = list(id_map["^"]) + list(id_map["_"])
    for c in phonemes:
        if strip_sec_stress and c == "ˌ":
            continue
        if c in id_map:
            seq.extend(id_map[c])
            seq.extend(id_map["_"])
    seq.extend(id_map["$"])
    return np.array([seq], dtype=np.int64)


# ---------- Análisis prosódico espejo de SituationalProsodyAnalyzer.kt ----------

def analyze_phrase_prosody(text: str) -> dict:
    trimmed = text.strip()
    lower = trimmed.lower()
    is_q = "¿" in trimmed or "?" in trimmed
    is_wh = False
    is_yn = False
    if is_q:
        q_start = trimmed.find("¿")
        after_q = (trimmed[q_start + 1:] if q_start >= 0 else trimmed).lstrip().lower()
        is_wh = any(after_q.startswith(p) for p in WH_PREFIXES)
        is_yn = not is_wh
    is_ex = "¡" in trimmed or "!" in trimmed
    is_dlg = "—" in trimmed or '"' in trimmed or "«" in trimmed or "»" in trimmed

    n = max(1, len(trimmed))
    # Focus positions
    candidates = []
    for m in re.finditer(r"[^\W\d_]+", trimmed, flags=re.UNICODE):
        w = m.group(0).lower()
        if w in STOPWORDS or len(w) < 4:
            continue
        pos = ((m.start() + m.end()) * 0.5) / n
        if 0.15 <= pos <= 0.80:
            sal = len(w) - 1.2 * abs(pos - 0.52)
            candidates.append((sal, pos))
    if not candidates:
        focus = [0.48] if len(trimmed) >= 18 else []
    else:
        candidates.sort(key=lambda x: x[0], reverse=True)
        focus = []
        for _, pos in candidates:
            if all(abs(pos - c) >= 0.30 for c in focus):
                focus.append(pos)
                if len(focus) >= 2:
                    break
        focus.sort()

    # Comma positions (enumerations / internal clauses)
    commas = []
    for m in re.finditer(r"[,;]", trimmed):
        pos = m.start() / n
        if 0.10 <= pos <= 0.88:
            commas.append(pos)

    return {
        "focus_positions": focus,
        "comma_positions": commas,
        "is_yn_question": is_yn,
        "is_wh_question": is_wh,
        "is_exclamation": is_ex,
        "is_dialogue": is_dlg,
    }


# ---------- Utilidades DSP compartidas ----------

def estimate_active_bounds(raw: np.ndarray, sr: int) -> tuple[int, int]:
    if len(raw) == 0:
        return 0, 0
    win = max(16, int(0.010 * sr))
    n_win = len(raw) // win
    if n_win == 0:
        return 0, len(raw) - 1
    ens = np.mean(raw[:n_win * win].reshape(n_win, win) ** 2, axis=1)
    mx = float(ens.max())
    if mx <= 1e-10:
        return 0, 0
    active = np.where(ens > mx * 0.002)[0]
    if len(active) == 0:
        return 0, 0
    return int(active[0] * win), min(len(raw) - 1, int((active[-1] + 1) * win))


def rms_speech(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    peak = float(np.max(np.abs(x)))
    gate = peak * 0.03
    sel = x[np.abs(x) > gate]
    return float(np.sqrt(np.mean(sel ** 2))) if len(sel) else 0.0


def biquad(x: np.ndarray, k: tuple[float, ...]) -> np.ndarray:
    from scipy.signal import lfilter
    b0, b1, b2, a1, a2 = k
    return lfilter([b0, b1, b2], [1.0, a1, a2], x).astype(np.float32)


def high_pass(f: float, sr: int):
    w = 2 * math.pi * f / sr
    al = math.sin(w) / (2 * 0.707)
    a0 = 1 + al
    return ((1 + math.cos(w)) / 2 / a0, -(1 + math.cos(w)) / a0, (1 + math.cos(w)) / 2 / a0, -2 * math.cos(w) / a0, (1 - al) / a0)


def low_pass(f: float, sr: int):
    w = 2 * math.pi * f / sr
    al = math.sin(w) / (2 * 0.707)
    a0 = 1 + al
    return ((1 - math.cos(w)) / 2 / a0, (1 - math.cos(w)) / a0, (1 - math.cos(w)) / 2 / a0, -2 * math.cos(w) / a0, (1 - al) / a0)


def peak_eq(f: float, q: float, db: float, sr: int):
    g = 10.0 ** (db / 40.0)
    w = 2 * math.pi * f / sr
    al = math.sin(w) / (2 * q)
    a0 = 1 + al / g
    return ((1 + al * g) / a0, -2 * math.cos(w) / a0, (1 - al * g) / a0, -2 * math.cos(w) / a0, (1 - al / g) / a0)


def median_filter(arr: np.ndarray, k: int = 5) -> np.ndarray:
    n = len(arr)
    if n < 3:
        return arr.copy()
    half = k // 2
    out = np.empty_like(arr)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.median(arr[lo:hi])
    return out


# ---------- WSOLA (espejo 1:1 de TimeStretchWsola.kt) ----------

def time_stretch_wsola(x: np.ndarray, sr: int, rate: float) -> np.ndarray:
    if len(x) == 0 or abs(rate - 1.0) < 0.01:
        return x.copy()
    rate = float(np.clip(rate, 0.5, 3.0))
    win_size = int(0.030 * sr) & ~1  # 660 @ 22050
    hs = win_size // 2               # 330
    delta = int(0.010 * sr)          # 220 (±10 ms)
    n = len(x)
    if n < win_size + hs:
        return x.copy()

    w = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(win_size) / win_size))).astype(np.float32)
    out_len = max(win_size, int(round(n / rate)) + hs)
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)

    # First window
    out[:win_size] += x[:win_size] * w
    norm[:win_size] += w
    natural_next = hs

    s_pos = hs
    while s_pos + win_size <= out_len:
        target = int(round(s_pos * rate))
        lo = max(0, target - delta)
        hi = min(n - win_size, target + delta)
        if lo > hi:
            break

        ref = x[natural_next : natural_next + win_size]
        ref_energy = float(np.dot(ref, ref))

        best = max(lo, min(hi, target))
        if ref_energy > 1e-8 and hi > lo:
            best_score = -2.0
            # Coarse pass (stride 4)
            step = 4
            for cand in range(lo, hi + 1, step):
                seg = x[cand : cand + win_size]
                e = float(np.dot(seg, seg))
                if e > 1e-8:
                    sc = float(np.dot(seg, ref)) / math.sqrt(e * ref_energy)
                    if sc > best_score:
                        best_score = sc
                        best = cand
            # Fine pass (±4)
            f_lo = max(lo, best - step)
            f_hi = min(hi, best + step)
            for cand in range(f_lo, f_hi + 1):
                seg = x[cand : cand + win_size]
                e = float(np.dot(seg, seg))
                if e > 1e-8:
                    sc = float(np.dot(seg, ref)) / math.sqrt(e * ref_energy)
                    if sc > best_score:
                        best_score = sc
                        best = cand

        out[s_pos : s_pos + win_size] += x[best : best + win_size] * w
        norm[s_pos : s_pos + win_size] += w
        natural_next = min(n - win_size, best + hs)
        s_pos += hs

    # Normalize safely
    valid = norm > 1e-3
    out[valid] /= norm[valid]
    # Trim trailing zeros beyond last placed frame
    actual_end = min(out_len, s_pos + win_size // 2)
    return np.nan_to_num(out[:actual_end], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ---------- TD-PSOLA (espejo 1:1 de ProsodyPsola.kt) ----------

def _yin_f0_track(x: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
    """Devuelve (f0_per_frame, hop, win) usando YIN (CMNDF) + interpolación parabólica."""
    hop = max(1, int(0.005 * sr))   # 5 ms
    win = max(64, int(0.030 * sr))  # 30 ms
    min_lag = max(4, int(sr / 360.0))
    max_lag = min(win - 1, int(sr / 75.0))
    if len(x) < win + max_lag + 2:
        return np.zeros(0, dtype=np.float32), hop, win

    a_start, a_end = estimate_active_bounds(x, sr)
    sp_rms = rms_speech(x[a_start : a_end + 1]) if a_end > a_start else rms_speech(x)
    e_thr_main = max(1e-10, (sp_rms * 0.08) ** 2)
    e_thr_tail = max(1e-10, (sp_rms * 0.04) ** 2)
    tail_sample = a_start + int((a_end - a_start) * 0.70)

    n_frames = (len(x) - win - max_lag) // hop + 1
    f0 = np.zeros(n_frames, dtype=np.float32)
    cmndf = np.empty(max_lag + 1, dtype=np.float64)

    for fi in range(n_frames):
        st = fi * hop
        seg = x[st : st + win].astype(np.float64)
        e = float(np.mean(seg * seg))
        e_thr = e_thr_tail if (st + win // 2 >= tail_sample) else e_thr_main
        if e < e_thr:
            continue
        running_sum = 0.0
        cmndf[0] = 1.0
        for tau in range(1, max_lag + 1):
            diff = seg - x[st + tau : st + tau + win]
            val = float(np.dot(diff, diff))
            running_sum += val
            cmndf[tau] = val * tau / running_sum if running_sum > 1e-12 else 1.0

        best_tau = -1
        tau = min_lag
        while tau < max_lag:
            if cmndf[tau] < 0.18:
                while tau + 1 < max_lag and cmndf[tau + 1] < cmndf[tau]:
                    tau += 1
                best_tau = tau
                break
            tau += 1
        if best_tau < 0:
            sub = cmndf[min_lag:max_lag]
            cand = int(np.argmin(sub)) + min_lag
            if cmndf[cand] < 0.28:
                best_tau = cand
        if best_tau > 0:
            t = best_tau
            if min_lag <= t < max_lag:
                y0 = cmndf[t - 1]
                y1 = cmndf[t]
                y2 = cmndf[t + 1]
                denom = 2.0 * (y0 - 2.0 * y1 + y2)
                shift = (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                shift = max(-0.5, min(0.5, shift))
                tau_interp = t + shift
            else:
                tau_interp = float(t)
            f0[fi] = sr / max(tau_interp, 1.0)

    # Bridge 1-2 frame gaps inside voiced stretches
    for i in range(1, n_frames - 1):
        if f0[i] == 0.0 and f0[i - 1] > 0.0 and f0[i + 1] > 0.0:
            if abs(f0[i - 1] - f0[i + 1]) / max(f0[i - 1], f0[i + 1]) < 0.25:
                f0[i] = 0.5 * (f0[i - 1] + f0[i + 1])

    # Median-5 filter and discard tiny islands (< 25 ms = 5 frames)
    i = 0
    while i < n_frames:
        if f0[i] > 0.0:
            j = i
            while j < n_frames and f0[j] > 0.0:
                j += 1
            if j - i < 5:
                f0[i:j] = 0.0
            else:
                f0[i:j] = median_filter(f0[i:j], 5)
            i = j
        else:
            i += 1
    return f0, hop, win


def _find_pitch_marks(x_lp: np.ndarray, island_start: int, island_end: int, f0_frames: np.ndarray, hop: int, win: int, sr: int) -> list[int]:
    seg = x_lp[island_start:island_end]
    if len(seg) < 16:
        return []
    # Consistent polarity per island
    max_pos = float(np.max(seg))
    max_neg = float(-np.min(seg))
    sign = 1.0 if max_pos >= max_neg else -1.0

    def local_t0(pos: int) -> int:
        fi = int(round((pos - win * 0.5) / hop))
        fi = max(0, min(len(f0_frames) - 1, fi))
        f = float(f0_frames[fi])
        if f <= 0.0:
            for d in range(1, 6):
                if fi - d >= 0 and f0_frames[fi - d] > 0:
                    f = float(f0_frames[fi - d]); break
                if fi + d < len(f0_frames) and f0_frames[fi + d] > 0:
                    f = float(f0_frames[fi + d]); break
        if f <= 0.0:
            f = 190.0
        return max(int(sr / 360.0), min(int(sr / 75.0), int(round(sr / f))))

    t0 = local_t0(island_start)
    first_end = min(island_end, island_start + int(1.2 * t0))
    first_seg = seg[: max(1, first_end - island_start)] * sign
    cur = island_start + int(np.argmax(first_seg))
    marks = [cur]

    while True:
        t0 = local_t0(cur)
        lo = cur + int(round(0.72 * t0))
        hi = cur + int(round(1.32 * t0))
        if lo >= island_end:
            break
        hi = min(island_end, hi)
        if hi <= lo:
            break
        sub = x_lp[lo:hi] * sign
        nxt = lo + int(np.argmax(sub))
        if nxt <= cur:
            break
        marks.append(nxt)
        cur = nxt
    return marks


def _compute_target_f0(
    pos: float,
    orig_f0: float,
    f0_med: float,
    a_start: int,
    a_end: int,
    sr: int,
    plan: dict,
) -> float:
    span = max(1.0, float(a_end - a_start))
    expand = float(plan.get("contour_expand", 0.35))
    if plan.get("is_dialogue", False):
        expand += 0.06
    base_pitch = float(plan.get("pitch", 1.0))

    # 1. Expand natural melody around phrase median (log-F0)
    ratio_nat = max(0.5, min(2.0, orig_f0 / max(f0_med, 1e-3)))
    f0_tgt = f0_med * (ratio_nat ** (1.0 + expand)) * base_pitch

    # 2. Focus word melodic lift
    focus_positions = plan.get("focus_positions", [])
    focus_lift = float(plan.get("focus_pitch_lift", 0.075))
    if focus_positions and focus_lift > 0.004:
        half_fw = 0.140 * sr
        f_add = 0.0
        for fp in focus_positions:
            fc = a_start + span * fp
            dist = abs(pos - fc)
            if dist < half_fw:
                bell = 0.5 * (1.0 + math.cos(math.pi * dist / half_fw))
                if bell > f_add:
                    f_add = bell
        f0_tgt *= (1.0 + focus_lift * f_add)

    # 3. Enumeration commas: gentle suspensive upward turn just before each comma
    comma_positions = plan.get("comma_positions", [])
    comma_lift = float(plan.get("comma_pitch_lift", 0.055))
    if comma_positions and comma_lift > 0.004:
        half_cw = 0.110 * sr
        c_add = 0.0
        for cp in comma_positions:
            # Peak slightly before the comma
            cc = a_start + span * cp - 0.060 * sr
            dist = abs(pos - cc)
            if dist < half_cw:
                bell = 0.5 * (1.0 + math.cos(math.pi * dist / half_cw))
                if bell > c_add:
                    c_add = bell
        f0_tgt *= (1.0 + comma_lift * c_add)

    # 4. Exclamation energetic lift near start/focus
    if plan.get("is_exclamation", False):
        ex_boost = 0.065 + 0.04 * min(1.0, expand / 0.45)
        u = max(0.0, min(1.0, (pos - a_start) / span))
        if u <= 0.65:
            shape = math.sin(math.pi * u / 0.65)
            f0_tgt *= (1.0 + ex_boost * shape)

    # 5. Questions: real rising intonation anchored to phrase median
    anchor = f0_med * base_pitch
    is_yn = plan.get("is_yn_question", False)
    is_wh = plan.get("is_wh_question", False)
    if is_yn:
        tail_len = 0.460 * sr
        tail_start = max(a_start, a_end - tail_len)
        if pos >= tail_start:
            u = max(0.0, min(1.0, (pos - tail_start) / max(1.0, a_end - tail_start)))
            rise = 0.24 + 0.08 * min(1.0, expand / 0.45)
            target_rise = anchor * (1.0 + rise * (u ** 1.2))
            blend = 0.5 * (1.0 - math.cos(math.pi * min(1.0, u * 1.4)))
            f0_tgt = max(f0_tgt, f0_tgt * (1.0 - blend) + target_rise * blend)
    elif is_wh:
        head_len = min(0.240 * sr, span * 0.35)
        if pos <= a_start + head_len:
            u = max(0.0, min(1.0, (pos - a_start) / max(1.0, head_len)))
            f0_tgt *= (1.0 + 0.07 * math.sin(math.pi * u))
        tail_len = 0.400 * sr
        tail_start = max(a_start, a_end - tail_len)
        if pos >= tail_start:
            u = max(0.0, min(1.0, (pos - tail_start) / max(1.0, a_end - tail_start)))
            rise = 0.15 + 0.06 * min(1.0, expand / 0.45)
            target_rise = anchor * (1.0 + rise * (u ** 1.2))
            blend = 0.5 * (1.0 - math.cos(math.pi * min(1.0, u * 1.4)))
            f0_tgt = max(f0_tgt, f0_tgt * (1.0 - blend) + target_rise * blend)

    # 6. Anti-caricature ceiling & protective floor (>= 145 Hz, never < 140 Hz)
    floor_hz = float(plan.get("min_tail_f0_hz", 145.0))
    if f0_tgt < floor_hz + 14.0:
        knee = 14.0
        if f0_tgt <= floor_hz - knee:
            f0_tgt = floor_hz
        else:
            x = (f0_tgt - floor_hz) / knee
            f0_tgt = max(floor_hz, floor_hz + knee * (0.5 * (x + math.sqrt(x * x + 0.20))))

    ceil_hz = min(310.0, f0_med * 1.48)
    f0_tgt = min(ceil_hz, f0_tgt)

    # 7. Clamp local ratio (up to 1.85 solely for rescuing very low tails < 145 Hz)
    max_ratio = 1.85 if orig_f0 < floor_hz else (1.48 if (is_yn or is_wh) else 1.38)
    ratio = max(0.80, min(max_ratio, f0_tgt / max(orig_f0, 1e-3)))
    result = orig_f0 * ratio
    if result < floor_hz:
        result = min(orig_f0 * 1.85, floor_hz)
    return result


def _compute_micro_rhythm(pos: float, a_start: int, a_end: int, sr: int, plan: dict) -> float:
    depth = float(plan.get("micro_rhythm_depth", 0.0))
    if depth <= 0.005:
        return 1.0
    span = max(1.0, float(a_end - a_start))
    # Slight lengthening on focus words
    best_focus = 0.0
    half_fw = 0.140 * sr
    for fp in plan.get("focus_positions", []):
        fc = a_start + span * fp
        dist = abs(pos - fc)
        if dist < half_fw:
            best_focus = max(best_focus, 0.5 * (1.0 + math.cos(math.pi * dist / half_fw)))
    # Slight pre-pause lengthening in last 180 ms
    pre_pause = 0.0
    if pos >= a_end - 0.180 * sr:
        u = max(0.0, min(1.0, (pos - (a_end - 0.180 * sr)) / (0.180 * sr)))
        pre_pause = u
    len_boost = max(best_focus, pre_pause * 0.85)
    # Slightly brisker in unstressed interior, lengthened on salient/pre-pause
    return 1.0 + depth * (len_boost - 0.35 * (1.0 - len_boost))


def prosody_psola(raw: np.ndarray, sr: int, plan: dict) -> np.ndarray:
    if len(raw) < int(0.08 * sr):
        return raw.copy()
    f0_frames, hop, win = _yin_f0_track(raw, sr)
    valid_f0 = f0_frames[f0_frames > 0.0]
    if len(valid_f0) < 5:
        return raw.copy()

    f0_med = float(np.median(valid_f0))
    a_start, a_end = estimate_active_bounds(raw, sr)
    # Zero-phase low-pass (<= 700 Hz) for stable glottal pitch-mark detection
    lp_k = low_pass(700.0, sr)
    x_lp = biquad(biquad(raw, lp_k)[::-1], lp_k)[::-1].astype(np.float32)

    # Identify voiced sample islands
    islands: list[tuple[int, int]] = []
    n_f = len(f0_frames)
    i = 0
    while i < n_f:
        if f0_frames[i] > 0.0:
            j = i
            while j < n_f and f0_frames[j] > 0.0:
                j += 1
            s_idx = max(0, int(i * hop + win * 0.25))
            e_idx = min(len(raw), int((j - 1) * hop + win * 0.75))
            if e_idx - s_idx >= int(0.025 * sr):
                if islands and s_idx < islands[-1][1] + int(0.008 * sr):
                    islands[-1] = (islands[-1][0], max(islands[-1][1], e_idx))
                else:
                    islands.append((s_idx, e_idx))
            i = j
        else:
            i += 1

    if not islands:
        return raw.copy()

    def f0_at_sample(pos: float) -> float:
        fi = int(round((pos - win * 0.5) / hop))
        fi = max(0, min(n_f - 1, fi))
        if f0_frames[fi] > 0.0:
            return float(f0_frames[fi])
        for d in range(1, 8):
            if fi - d >= 0 and f0_frames[fi - d] > 0.0:
                return float(f0_frames[fi - d])
            if fi + d < n_f and f0_frames[fi + d] > 0.0:
                return float(f0_frames[fi + d])
        return f0_med

    cf_n = max(1, int(0.005 * sr))  # 5 ms crossfade at island borders
    pieces: list[np.ndarray] = []
    cursor = 0

    for (s_idx, e_idx) in islands:
        if s_idx > cursor:
            pieces.append(raw[cursor:s_idx])

        marks = _find_pitch_marks(x_lp, s_idx, e_idx, f0_frames, hop, win, sr)
        if len(marks) < 3:
            pieces.append(raw[s_idx:e_idx])
            cursor = e_idx
            continue

        # Synthesize voiced island via TD-PSOLA with Hann window 2 * T0_a and exact norm[]
        m_arr = np.array(marks, dtype=np.int32)
        m_f0 = np.array([f0_at_sample(m) for m in marks], dtype=np.float32)

        # Build synthesis marks inside relative coordinates [0, island_len]
        island_len = e_idx - s_idx
        max_out_len = int(island_len * 1.25) + int(0.02 * sr)
        y_isl = np.zeros(max_out_len, dtype=np.float32)
        norm_isl = np.zeros(max_out_len, dtype=np.float32)

        t_ana = float(s_idx)
        t_syn = 0.0
        while t_ana < e_idx - 1 and int(t_syn) < max_out_len:
            # Find nearest analysis mark
            idx = int(np.searchsorted(m_arr, int(round(t_ana))))
            if idx >= len(m_arr):
                idx = len(m_arr) - 1
            elif idx > 0 and abs(m_arr[idx] - t_ana) > abs(t_ana - m_arr[idx - 1]):
                idx -= 1

            mk = int(m_arr[idx])
            orig_f0 = float(m_f0[idx])
            period_a = max(int(sr / 360.0), min(int(sr / 75.0), int(round(sr / orig_f0))))

            tgt_f0 = _compute_target_f0(t_ana, orig_f0, f0_med, a_start, a_end, sr, plan)
            t0_syn = sr / max(tgt_f0, 75.0)
            dur_sc = _compute_micro_rhythm(t_ana, a_start, a_end, sr, plan)

            # Symmetric Hann grain of radius period_a centered at mk
            half = period_a
            g_len = 2 * half + 1
            w = 0.5 * (1.0 + np.cos(np.pi * np.arange(-half, half + 1) / max(1, half)))
            out_center = int(round(t_syn))

            # Clamp valid copy range
            src_lo = max(0, mk - half)
            src_hi = min(len(raw), mk + half + 1)
            dst_lo = out_center + (src_lo - mk)
            dst_hi = out_center + (src_hi - mk)
            if dst_lo < 0:
                src_lo += -dst_lo
                dst_lo = 0
            if dst_hi > max_out_len:
                src_hi -= (dst_hi - max_out_len)
                dst_hi = max_out_len
            if src_hi > src_lo and dst_hi > dst_lo:
                w_lo = src_lo - (mk - half)
                w_hi = w_lo + (src_hi - src_lo)
                ww = w[w_lo:w_hi].astype(np.float32)
                y_isl[dst_lo:dst_hi] += raw[src_lo:src_hi] * ww
                norm_isl[dst_lo:dst_hi] += ww

            t_syn += t0_syn
            t_ana += t0_syn / max(0.85, min(1.18, dur_sc))

        out_len = max(1, min(max_out_len, int(round(t_syn))))
        y_out = y_isl[:out_len]
        n_out = norm_isl[:out_len]
        mask = n_out > 1e-3
        y_out[mask] /= n_out[mask]
        # Fall back to raw edge fade only if normalization gap
        if not mask[:min(cf_n, out_len)].all():
            for k in range(min(cf_n, out_len, island_len)):
                if not mask[k]:
                    y_out[k] = raw[s_idx + k]
        # 5 ms boundary crossfade with raw island endpoints to avoid clicks
        cf = min(cf_n, out_len // 3, island_len // 3)
        if cf > 1:
            ramp = np.linspace(0.0, 1.0, cf, dtype=np.float32)
            y_out[:cf] = raw[s_idx : s_idx + cf] * (1.0 - ramp) + y_out[:cf] * ramp
            y_out[-cf:] = y_out[-cf:] * (1.0 - ramp) + raw[e_idx - cf : e_idx] * ramp

        pieces.append(y_out)
        cursor = e_idx

    if cursor < len(raw):
        pieces.append(raw[cursor:])

    result = np.concatenate(pieces).astype(np.float32)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ---------- CinemaMaster (baseline v3.1.0 y nuevo viva) ----------

def gated_dynamics(x: np.ndarray, sr: int, gentle: bool = False) -> None:
    rms = rms_speech(x)
    if rms <= 1e-5:
        return
    thr_hi = rms * (1.55 if gentle else 1.35)
    thr_weak_lo = rms * 0.10
    thr_weak_hi = rms * 0.50
    thr_noise = rms * 0.030
    att_sq = math.exp(-1.0 / (0.018 * sr))
    rel_sq = math.exp(-1.0 / (0.090 * sr))
    g_alpha = math.exp(-1.0 / (0.025 * sr))
    comp_exp = 0.30 if gentle else 0.44
    weak_boost = 0.22 if gentle else 0.28
    env_sq = 0.0
    g_smooth = 1.0
    for i in range(len(x)):
        a = abs(float(x[i]))
        a_sq = a * a
        env_sq = att_sq * env_sq + (1.0 - att_sq) * a_sq if a_sq > env_sq else rel_sq * env_sq + (1.0 - rel_sq) * a_sq
        env = math.sqrt(env_sq)
        if env > thr_hi:
            target_gain = (thr_hi / env) ** comp_exp
        elif thr_weak_lo <= env <= thr_weak_hi:
            u = (env - thr_weak_lo) / (thr_weak_hi - thr_weak_lo)
            target_gain = 1.0 + weak_boost * math.sin(math.pi * u)
        elif env < thr_noise:
            ratio = min(1.0, max(0.0, env / max(thr_noise, 1e-9)))
            target_gain = max(0.35, ratio ** 0.50)
        else:
            target_gain = 1.0
        g_smooth = g_alpha * g_smooth + (1.0 - g_alpha) * target_gain
        x[i] *= g_smooth


def apply_word_energy_dynamics(x: np.ndarray, sr: int, focus_positions: list[float], boost_db: float, depth_db: float = 0.0) -> None:
    if (not focus_positions or boost_db <= 0.05) and depth_db <= 0.05:
        return
    if len(x) < sr // 10:
        return
    a_start, a_end = estimate_active_bounds(x, sr)
    span = a_end - a_start
    if span < int(0.25 * sr):
        return
    half_w = int(0.130 * sr)
    if depth_db > 0.05 and focus_positions:
        # Subtle dynamic envelope: slight dip on unstressed gaps, clear lift on focus words
        gains = np.full(len(x), 10.0 ** (-depth_db / 20.0), dtype=np.float32)
        gains[:a_start] = 1.0
        gains[a_end:] = 1.0
        peak_lin = 10.0 ** (boost_db / 20.0)
        base_lin = 10.0 ** (-depth_db / 20.0)
        for fp in focus_positions:
            center = a_start + int(span * fp)
            lo = max(a_start, center - half_w)
            hi = min(a_end, center + half_w)
            if hi <= lo:
                continue
            u = np.linspace(-1.0, 1.0, hi - lo, dtype=np.float32)
            bell = 0.5 * (1.0 + np.cos(np.pi * u))
            gains[lo:hi] = np.maximum(gains[lo:hi], base_lin + (peak_lin - base_lin) * bell)
        x *= gains
    elif focus_positions and boost_db > 0.05:
        peak_gain = 10.0 ** (boost_db / 20.0) - 1.0
        for fp in focus_positions:
            center = a_start + int(span * fp)
            lo = max(0, center - half_w)
            hi = min(len(x), center + half_w)
            if hi <= lo:
                continue
            u = np.linspace(-1.0, 1.0, hi - lo, dtype=np.float32)
            bell = 0.5 * (1.0 + np.cos(np.pi * u))
            x[lo:hi] *= (1.0 + peak_gain * bell)


def level_audio(x: np.ndarray, gain_db: float, target_dbfs: float = -19.0) -> np.ndarray:
    rms = rms_speech(x)
    if rms <= 1e-5:
        return x
    target = 10.0 ** ((target_dbfs + gain_db) / 20.0)
    g = min(12.0, target / rms)
    scaled = x * g
    a = np.abs(scaled)
    return np.where(a <= 0.80, scaled, np.sign(scaled) * (0.80 + 0.18 * (1.0 - np.exp(-(a - 0.80) / 0.18)))).astype(np.float32)


def master_baseline_v310(raw: np.ndarray, sr: int, plan: dict) -> np.ndarray:
    """Espejo exacto de CinemaMaster.kt de v3.1.0 (remuestreo)."""
    if len(raw) == 0:
        return raw
    base_pitch = plan["pitch"]
    end_pitch = plan["end_pitch"]
    focus_positions = plan["focus_positions"]
    focus_lift = plan["focus_pitch_lift"]
    a_start, a_end = estimate_active_bounds(raw, sr)
    span = max(1, a_end - a_start)
    contour_len = max(1, int(0.30 * sr))
    contour_start = max(a_start, a_end - contour_len)
    has_tail = abs(end_pitch) >= 0.004 and a_end > contour_start + sr // 50
    has_focus = bool(focus_positions) and focus_lift >= 0.004 and span >= int(0.25 * sr)
    if abs(base_pitch - 1.0) < 0.003 and not has_tail and not has_focus:
        x = raw.copy()
    else:
        inv_c = 1.0 / max(1, a_end - contour_start)
        half_fw = 0.140 * sr
        f_centers = [a_start + span * fp for fp in focus_positions] if has_focus else []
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
            if has_tail and pos >= contour_start:
                u = min(1.0, max(0.0, (pos - contour_start) * inv_c))
                inst *= (1.0 + end_pitch * 0.5 * (1.0 - math.cos(math.pi * u)))
            pos += min(1.25, max(0.80, inst))
        x = np.array(out, dtype=np.float32)

    declick = min(max(1, int(0.003 * sr)), len(x) // 4)
    if declick > 0:
        r3 = np.linspace(0.0, 1.0, declick, dtype=np.float32)
        x[:declick] *= r3; x[-declick:] *= r3[::-1]
    pad_n = int(plan.get("pad_ms", 60) * sr / 1000.0)
    if pad_n > 0:
        x = np.pad(x, (pad_n, pad_n), mode="constant")
    x = biquad(x, high_pass(90.0, sr))
    x = biquad(x, peak_eq(180.0, 1.1, plan["warmth_db"], sr))
    x = biquad(x, peak_eq(400.0, 1.0, -2.4, sr))
    if abs(plan["presence_db"]) > 0.05:
        x = biquad(x, peak_eq(2850.0, 0.95, plan["presence_db"] * 0.7, sr))
    if plan["velvet_cut_db"] < -0.05:
        x = biquad(x, peak_eq(3150.0, 1.0, max(-1.0, plan["velvet_cut_db"]), sr))
    apply_word_energy_dynamics(x, sr, focus_positions, plan["focus_boost_db"], depth_db=0.0)
    gated_dynamics(x, sr, gentle=False)
    x = level_audio(x, plan["gain_db"], -19.0)
    fade = min(max(1, int(0.015 * sr)), len(x) // 4)
    if fade > 0:
        rf = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        x[:fade] *= rf; x[-fade:] *= rf[::-1]
    return x


def master_viva(raw: np.ndarray, sr: int, plan: dict) -> np.ndarray:
    """Espejo exacto del nuevo CinemaMaster.kt (TD-PSOLA + WSOLA + EQ seca + energía)."""
    if len(raw) == 0:
        return raw
    x = prosody_psola(raw, sr, plan) if plan.get("use_psola", True) else raw.copy()
    ts_rate = float(plan.get("time_stretch_rate", 1.0))
    if abs(ts_rate - 1.0) >= 0.01:
        x = time_stretch_wsola(x, sr, ts_rate)
    declick = min(max(1, int(0.003 * sr)), len(x) // 4)
    if declick > 0:
        r3 = np.linspace(0.0, 1.0, declick, dtype=np.float32)
        x[:declick] *= r3; x[-declick:] *= r3[::-1]
    pad_n = int(plan.get("pad_ms", 60) * sr / 1000.0)
    if pad_n > 0:
        x = np.pad(x, (pad_n, pad_n), mode="constant")
    x = biquad(x, high_pass(90.0, sr))
    x = biquad(x, peak_eq(180.0, 1.1, plan["warmth_db"], sr))
    x = biquad(x, peak_eq(400.0, 1.0, -2.4, sr))
    if abs(plan["presence_db"]) > 0.05:
        x = biquad(x, peak_eq(2850.0, 0.95, plan["presence_db"] * 0.7, sr))
    if plan["velvet_cut_db"] < -0.05:
        x = biquad(x, peak_eq(3150.0, 1.0, max(-1.0, plan["velvet_cut_db"]), sr))
    apply_word_energy_dynamics(
        x, sr, plan["focus_positions"], plan["focus_boost_db"], depth_db=plan.get("word_energy_depth_db", 1.0)
    )
    gated_dynamics(x, sr, gentle=True)
    x = level_audio(x, plan["gain_db"], -19.0)
    fade = min(max(1, int(0.015 * sr)), len(x) // 4)
    if fade > 0:
        rf = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        x[:fade] *= rf; x[-fade:] *= rf[::-1]
    return x


# ---------- Métricas Praat y s/z ----------

def sibilant_band_db(wav: np.ndarray, sr: int = SR) -> float:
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


def praat_metrics(wav: np.ndarray, sr: int = SR) -> dict:
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=75.0, pitch_ceiling=400.0)
    vals = pitch.selected_array["frequency"]
    voiced = vals[vals > 0]
    if len(voiced) < 3:
        return {"f0_med": 0.0, "mel_sd_st": 0.0, "f0_p05": 0.0, "f0_p95": 0.0, "f0_min_tail": 0.0, "tail_ratio": 1.0, "hnr_db": 0.0}
    med = float(np.median(voiced))
    st = 12.0 * np.log2(voiced / med)
    tail_n = max(5, len(voiced) // 5)
    tail = voiced[-tail_n:]
    hnr_obj = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=75.0)
    hv = hnr_obj.values[0]
    hv = hv[hv > -20.0]
    return {
        "f0_med": med,
        "mel_sd_st": float(np.std(st)),
        "f0_p05": float(np.percentile(voiced, 5)),
        "f0_p95": float(np.percentile(voiced, 95)),
        "f0_min_tail": float(np.min(tail)),
        "f0_med_tail": float(np.median(tail)),
        "tail_ratio": float(np.median(tail) / med),
        "hnr_db": float(np.mean(hv)) if len(hv) else 0.0,
    }


def norm_word(w: str) -> str:
    w = w.lower().strip()
    w = "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-zñ0-9]", "", w)


def word_errors(ref: str, hyp: str) -> tuple[int, int, list[tuple[str, str]]]:
    r_words = [norm_word(w) for w in re.findall(r"[^\W_]+", ref, flags=re.UNICODE)]
    h_words = [norm_word(w) for w in re.findall(r"[^\W_]+", hyp, flags=re.UNICODE)]
    r_words = [w for w in r_words if w]
    h_words = [w for w in h_words if w]
    sm = SequenceMatcher(None, r_words, h_words)
    errs = 0
    diffs = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        elif op == "replace":
            errs += max(i2 - i1, j2 - j1)
            diffs.append((" ".join(r_words[i1:i2]), " ".join(h_words[j1:j2])))
        elif op == "delete":
            errs += (i2 - i1)
            diffs.append((" ".join(r_words[i1:i2]), "<DEL>"))
        elif op == "insert":
            errs += (j2 - j1)
            diffs.append(("<INS>", " ".join(h_words[j1:j2])))
    return errs, len(r_words), diffs


_UNITS_ES = [
    "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
    "diez", "once", "doce", "trece", "catorce", "quince", "dieciseis", "diecisiete",
    "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidos", "veintitres",
    "veinticuatro", "veinticinco", "veintiseis", "veintisiete", "veintiocho", "veintinueve",
]
_TENS_ES = ["", "", "veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"]


def digits_to_es_words(text: str) -> str:
    def rep(m):
        n = int(m.group(0))
        if n < 30:
            return _UNITS_ES[n]
        if n < 100:
            t, r = divmod(n, 10)
            return _TENS_ES[t] if r == 0 else f"{_TENS_ES[t]} y {_UNITS_ES[r]}"
        return m.group(0)
    return re.sub(r"\b\d{1,2}\b", rep, text)


def word_errors_clean(ref: str, hyp: str) -> tuple[int, int, list[tuple[str, str]]]:
    """Mismo cálculo WER normalizando dígitos 0..99 a palabras españolas en ref y hyp."""
    return word_errors(digits_to_es_words(ref), digits_to_es_words(hyp))


def save_wav(path: Path, wav: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def wav_to_mp3(wav_path: Path, mp3_path: Path, bitrate: str = "192k") -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path), "-ar", str(SR), "-ac", "1", "-b:a", bitrate, str(mp3_path)],
        check=True,
    )


def make_plan(mode: str, text: str, ext_rate: float = 1.0, contour_expand: float = 0.35, use_psola: bool = True, noise_scale: float = 0.45, noise_w: float = 0.35) -> dict:
    pr = analyze_phrase_prosody(text)
    is_q = pr["is_yn_question"] or pr["is_wh_question"]
    is_ex = pr["is_exclamation"]
    if mode == "baseline":
        pitch = 0.955 * (1.010 if is_q else (0.992 if is_ex else 1.0))
        pitch = max(0.95, min(1.04, pitch))
        speed = max(0.5, min(3.0, 0.95 * 0.932 * (1.01 if is_q else 1.0) * ext_rate))
        return {
            "length_scale": pitch / speed,
            "noise_scale": 0.58,
            "noise_w": 0.48,
            "pitch": pitch,
            "warmth_db": 2.22,
            "presence_db": 0.3 if is_ex else 0.0,
            "gain_db": 0.4 if is_ex else 0.0,
            "end_pitch": 0.042 if is_q else 0.0,
            "velvet_cut_db": -0.9,
            "pad_ms": 60,
            "focus_positions": pr["focus_positions"],
            "focus_pitch_lift": 0.040,
            "focus_boost_db": 1.5,
            "min_tail_f0_hz": 149.0,
            "strip_sec_stress": True,
        }
    else:
        pitch = 0.985 * (1.010 if is_q else (1.005 if is_ex else 1.0))
        pitch = max(0.95, min(1.04, pitch))
        # Natural articulation speed ALWAYS (ext_rate goes to WSOLA!)
        nat_speed = 0.92 * (1.01 if is_q else 1.0)
        return {
            "length_scale": pitch / nat_speed,
            "time_stretch_rate": ext_rate,
            "noise_scale": noise_scale,
            "noise_w": noise_w,
            "pitch": pitch,
            "warmth_db": 2.0,
            "presence_db": 0.4 if is_ex else 0.1,
            "gain_db": 0.4 if is_ex else 0.0,
            "end_pitch": 0.0,
            "velvet_cut_db": -0.8,
            "pad_ms": 60,
            "focus_positions": pr["focus_positions"],
            "comma_positions": pr["comma_positions"],
            "is_yn_question": pr["is_yn_question"],
            "is_wh_question": pr["is_wh_question"],
            "is_exclamation": pr["is_exclamation"],
            "is_dialogue": pr["is_dialogue"],
            "contour_expand": contour_expand,
            "focus_pitch_lift": 0.060 + 0.080 * contour_expand,   # 0.080 @ 0.25, 0.096 @ 0.45
            "comma_pitch_lift": 0.045 + 0.055 * contour_expand,   # 0.059 @ 0.25, 0.070 @ 0.45
            "focus_boost_db": 1.6 + 1.8 * contour_expand,         # 2.05 dB @ 0.25, 2.41 dB @ 0.45
            "word_energy_depth_db": 0.9 + 0.9 * contour_expand,   # 1.12 dB @ 0.25, 1.30 dB @ 0.45
            "micro_rhythm_depth": 0.05 + 0.06 * contour_expand,   # 0.065 @ 0.25, 0.077 @ 0.45
            "min_tail_f0_hz": 145.0,
            "strip_sec_stress": False,
            "use_psola": use_psola,
        }


def synth_raw(sess: ort.InferenceSession, ph: str, id_map: dict, plan: dict) -> np.ndarray:
    inp = encode_piper(ph, id_map, strip_sec_stress=plan["strip_sec_stress"])
    wav = sess.run(
        None,
        {
            "input": inp,
            "input_lengths": np.array([inp.shape[1]], dtype=np.int64),
            "scales": np.array([plan["noise_scale"], plan["length_scale"], plan["noise_w"]], dtype=np.float32),
            "sid": np.array([SID_FEMALE], dtype=np.int64),
        },
    )[0].reshape(-1).astype(np.float32)
    return wav


def load_whisper(model_size: str = "small"):
    from faster_whisper import WhisperModel
    return WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=4)


def transcribe_wav(model, wav: np.ndarray, sr: int = SR, beam_size: int = 5) -> str:
    from scipy.signal import resample_poly
    g = math.gcd(sr, 16000)
    w16 = resample_poly(wav.astype(np.float32), 16000 // g, sr // g).astype(np.float32)
    segs, _ = model.transcribe(w16, language="es", beam_size=beam_size, vad_filter=False, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs).strip()


def evaluate_suite(
    mode: str,
    rates: list[float],
    contour_expand: float = 0.35,
    use_psola: bool = True,
    noise_scale: float = 0.45,
    noise_w: float = 0.35,
    overrides: dict | None = None,
    label: str = "",
    beam_size: int = 5,
    skip_sz: bool = False,
    strip_sec_stress_override: bool | None = None,
):
    cfg = json.loads((ASSETS / "voz.json").read_text(encoding="utf-8"))
    id_map = cfg["phoneme_id_map"]
    lex = load_lexicon()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ASSETS / "voz.onnx"), opts, providers=["CPUExecutionProvider"])
    wmodel = load_whisper("small")

    print(f"\n================ {label or mode.upper()} ================", flush=True)
    ov = overrides if overrides is not None else (PRONUNCIATION_OVERRIDES if mode == "viva" else {})

    # 1. 12 pares s/z
    passed = -1
    deltas = [0.0]
    if not skip_sz:
        p_plan = make_plan(mode, "casa", 1.0, contour_expand, use_psola, noise_scale, noise_w)
        if strip_sec_stress_override is not None:
            p_plan["strip_sec_stress"] = strip_sec_stress_override
        passed = 0
        deltas = []
        for ws, wz in MINIMAL_PAIRS:
            rs = synth_raw(sess, phonemize_text(ws, lex, ov), id_map, p_plan)
            rz = synth_raw(sess, phonemize_text(wz, lex, ov), id_map, p_plan)
            ms = master_baseline_v310(rs, SR, p_plan) if mode == "baseline" else master_viva(rs, SR, p_plan)
            mz = master_baseline_v310(rz, SR, p_plan) if mode == "baseline" else master_viva(rz, SR, p_plan)
            d = sibilant_band_db(ms) - sibilant_band_db(mz)
            deltas.append(d)
            if d >= 4.0:
                passed += 1
        print(f"Pares s/z (Δ >= 4 dB): {passed}/12 | media={np.mean(deltas):+.2f} dB (min={np.min(deltas):+.2f}, max={np.max(deltas):+.2f})", flush=True)

    # 2. 64 frases a cada velocidad
    summary = {"label": label or mode, "sz_passed": passed, "sz_mean_db": float(np.mean(deltas)), "rates": {}}
    for r in rates:
        t_start = time.time()
        total_err = 0
        clean_err = 0
        total_words = 0
        all_diffs = []
        f0_meds, mel_sds, q_ratios, min_tails, hnrs = [], [], [], [], []
        below_140 = 0
        for idx, sent in enumerate(SENTENCES_64):
            plan = make_plan(mode, sent, r, contour_expand, use_psola, noise_scale, noise_w)
            if strip_sec_stress_override is not None:
                plan["strip_sec_stress"] = strip_sec_stress_override
            ph = phonemize_text(sent, lex, ov)
            raw = synth_raw(sess, ph, id_map, plan)
            wav = master_baseline_v310(raw, SR, plan) if mode == "baseline" else master_viva(raw, SR, plan)
            hyp = transcribe_wav(wmodel, wav, SR, beam_size=beam_size)
            e, nw, diffs = word_errors(sent, hyp)
            ec, _, diffs_c = word_errors_clean(sent, hyp)
            total_err += e
            clean_err += ec
            total_words += nw
            if diffs:
                all_diffs.append((idx + 1, sent, hyp, diffs, diffs_c))
            if r == 1.0:
                pm = praat_metrics(wav, SR)
                if pm["f0_med"] > 0:
                    f0_meds.append(pm["f0_med"])
                    mel_sds.append(pm["mel_sd_st"])
                    min_tails.append(pm["f0_min_tail"])
                    hnrs.append(pm["hnr_db"])
                    if pm["f0_min_tail"] < 140.0:
                        below_140 += 1
                    if "¿" in sent or "?" in sent:
                        q_ratios.append(pm["tail_ratio"])
            if (idx + 1) % 16 == 0:
                print(f"  [{r:.1f}x] {idx+1}/64 frases ({time.time()-t_start:.1f}s) bruto={total_err}/{total_words} limpio={clean_err}/{total_words}", flush=True)
        wer = 100.0 * total_err / max(1, total_words)
        wer_c = 100.0 * clean_err / max(1, total_words)
        print(f"Velocidad {r:.1f}x -> bruto {total_err}/{total_words} ({wer:.2f}%) | limpio {clean_err}/{total_words} ({wer_c:.2f}%) en {len(all_diffs)}/64 frases ({time.time()-t_start:.1f}s)", flush=True)
        if r == 1.0 and f0_meds:
            print(
                f"  Praat 1.0x -> F0 med={np.median(f0_meds):.1f} Hz | mel SD={np.mean(mel_sds):.2f} st | "
                f"HNR={np.mean(hnrs):.2f} dB | min tail F0={np.min(min_tails):.1f} Hz (<140 Hz: {below_140}/64) | "
                f"preguntas tail/med={np.mean(q_ratios):.3f} ({12*math.log2(max(np.mean(q_ratios), 1e-3)):+.2f} st)",
                flush=True,
            )
        if all_diffs:
            for i, s, h, d, dc in all_diffs:
                if dc:
                    print(f"    [{i:02d}] {dc}", flush=True)
        summary["rates"][str(r)] = {
            "errors": total_err,
            "clean_errors": clean_err,
            "words": total_words,
            "wer_pct": round(wer, 2),
            "clean_wer_pct": round(wer_c, 2),
            "bad_sentences": len(all_diffs),
            "diffs": [{"id": i, "ref": s, "hyp": h, "diffs": d, "diffs_clean": dc} for i, s, h, d, dc in all_diffs],
        }
        if r == 1.0 and f0_meds:
            summary["praat_1x"] = {
                "f0_med_hz": round(float(np.median(f0_meds)), 1),
                "mel_sd_st": round(float(np.mean(mel_sds)), 2),
                "hnr_db": round(float(np.mean(hnrs)), 2),
                "min_tail_f0_hz": round(float(np.min(min_tails)), 1),
                "below_140_count": below_140,
                "q_tail_ratio": round(float(np.mean(q_ratios)), 3) if q_ratios else 0.0,
            }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "viva"], default="baseline")
    ap.add_argument("--rates", default="1.0")
    ap.add_argument("--expand", type=float, default=0.35)
    ap.add_argument("--no-psola", action="store_true")
    ap.add_argument("--noise-scale", type=float, default=0.45)
    ap.add_argument("--noise-w", type=float, default=0.35)
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--skip-sz", action="store_true")
    ap.add_argument("--keep-sec-stress", action="store_true")
    ap.add_argument("--overrides-json", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    overrides = None
    if args.overrides_json:
        overrides = json.loads(Path(args.overrides_json).read_text(encoding="utf-8"))

    strip_ov = False if args.keep_sec_stress else None
    rates = [float(r) for r in args.rates.split(",")]
    res = evaluate_suite(
        mode=args.mode,
        rates=rates,
        contour_expand=args.expand,
        use_psola=not args.no_psola,
        noise_scale=args.noise_scale,
        noise_w=args.noise_w,
        overrides=overrides,
        label=args.label,
        beam_size=args.beam_size,
        skip_sz=args.skip_sz,
        strip_sec_stress_override=strip_ov,
    )
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
