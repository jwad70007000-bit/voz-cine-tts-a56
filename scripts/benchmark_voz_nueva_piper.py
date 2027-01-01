#!/usr/bin/env python3
"""Camino A (Piper es_ES): Audita y compara voces masculinas y femeninas libres,
y genera muestras afinadas para VOZ 1 (GARGANTA) y VOZ 2 (VIBRATO) sin tocar la app.

Modelos evaluados (licencias auditadas):
  - es_ES-davefx-medium     (CC0, 22,05 kHz, 1 locutor)
  - es_ES-sharvard-medium   (CC BY 3.0, 22,05 kHz, sid=0 masculino)
  - es_ES-mls_10246-low     (CC BY 4.0, 16 kHz, OpenSLR-94 — auditoría femenina)
  - es_ES-mls_9972-low      (CC BY 4.0, 16 kHz, OpenSLR-94 — auditoría femenina)

Métricas medidas sobre el mismo texto de 162 palabras en 5 párrafos:
  - 12 pares mínimos s/z (4–10 kHz, >= +4 dB)
  - Errores ASR con Whisper `small` (es)
  - F0 mediana, p05 y mínimo por frase (Praat To Pitch)
  - Melodía interna (SD en semitonos)
  - HNR (Praat To Harmonicity cc)
  - Velocidad (ppm), pausa media / CV, tiempo de cálculo y RTF
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
import wave
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import onnxruntime as ort
import parselmouth
from parselmouth.praat import call as praat_call

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_deleite as bd

SCRATCH_PIPER = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d0fce4cf-1853-43ca-83b0-4c4d4971afdb/scratch/piper_es"
)
SCRATCH_OUT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d0fce4cf-1853-43ca-83b0-4c4d4971afdb/scratch/voz_nueva_out"
)
MUESTRAS_NUEVA = ROOT / "muestras" / "nueva"

MODELS = {
    "davefx": {
        "onnx": SCRATCH_PIPER / "es_ES-davefx-medium.onnx",
        "json": SCRATCH_PIPER / "es_ES-davefx-medium.onnx.json",
        "sid": None,
        "license": "CC0 (OHF-Voice/voice-datasets)",
    },
    "sharvard_m": {
        "onnx": ROOT / "app" / "src" / "main" / "assets" / "castellano" / "voz.onnx",
        "json": ROOT / "app" / "src" / "main" / "assets" / "castellano" / "voz.json",
        "sid": 0,
        "license": "CC BY 3.0 (Universidad de Edimburgo, Sharvard)",
    },
    "mls_10246": {
        "onnx": SCRATCH_PIPER / "es_ES-mls_10246-low.onnx",
        "json": SCRATCH_PIPER / "es_ES-mls_10246-low.onnx.json",
        "sid": None,
        "license": "CC BY 4.0 (OpenSLR-94 MLS, 16 kHz low)",
    },
    "mls_9972": {
        "onnx": SCRATCH_PIPER / "es_ES-mls_9972-low.onnx",
        "json": SCRATCH_PIPER / "es_ES-mls_9972-low.onnx.json",
        "sid": None,
        "license": "CC BY 4.0 (OpenSLR-94 MLS, 16 kHz low)",
    },
}


def load_model(key: str):
    info = MODELS[key]
    cfg = json.loads(info["json"].read_text(encoding="utf-8"))
    sr = int(cfg["audio"]["sample_rate"])
    id_map = cfg["phoneme_id_map"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(info["onnx"]), opts, providers=["CPUExecutionProvider"])
    input_names = {i.name for i in sess.get_inputs()}
    return sess, id_map, sr, info["sid"], input_names, cfg


def encode_piper_with_secondary(phonemes: str, id_map: dict[str, list[int]]) -> np.ndarray:
    """Codifica fonemas conservando el acento secundario ˌ (id 121 en es_ES-sharvard-medium)."""
    seq = list(id_map["^"]) + list(id_map["_"])
    for c in phonemes:
        if c in id_map:
            seq.extend(id_map[c])
            seq.extend(id_map["_"])
    seq.extend(id_map["$"])
    return np.array([seq], dtype=np.int64)


def synth_once(sess, input_names, id_map, sid, text: str, lex: dict, noise_scale: float, length_scale: float, noise_w: float, keep_secondary: bool = False):
    ph = bd.phonemize_text(text, lex)
    inp = encode_piper_with_secondary(ph, id_map) if keep_secondary else bd.encode_piper(ph, id_map)
    feeds = {
        "input": inp,
        "input_lengths": np.array([inp.shape[1]], dtype=np.int64),
        "scales": np.array([noise_scale, length_scale, noise_w], dtype=np.float32),
    }
    if "sid" in input_names and sid is not None:
        feeds["sid"] = np.array([sid], dtype=np.int64)
    raw = sess.run(None, feeds)[0].reshape(-1).astype(np.float32)
    return raw, bd.count_phonemes(ph)


def score_take_range(
    raw: np.ndarray,
    sr: int,
    phoneme_count: int,
    length_scale: float,
    f0_min_hz: float,
    f0_max_hz: float,
    tail_floor_hz: float,
) -> float:
    fl = int(0.032 * sr)
    hop = int(0.016 * sr)
    min_lag = max(1, int(sr / f0_max_hz))
    max_lag = min(fl - 1, int(sr / f0_min_hz))
    if len(raw) < fl + hop or max_lag <= min_lag:
        return -100.0
    ens = np.array([float(np.mean(raw[i : i + fl] ** 2)) for i in range(0, len(raw) - fl, hop)])
    if len(ens) == 0 or ens.max() < 1e-8:
        return -100.0
    thr = float(np.percentile(ens, 50))
    hnrs, f0s, f0_pos = [], [], []
    for idx, i in enumerate(range(0, len(raw) - fl, hop)):
        if ens[idx] < thr or ens[idx] < 1e-6:
            continue
        seg = raw[i : i + fl] - np.mean(raw[i : i + fl])
        c = np.correlate(seg, seg, mode="full")[fl - 1 :]
        if c[0] <= 1e-10:
            continue
        r_slice = c[min_lag:max_lag] / c[0]
        off = int(np.argmax(r_slice))
        r = float(r_slice[off])
        if r > 0.35:
            rc = min(0.995, r)
            hnrs.append(10.0 * math.log10(rc / (1.0 - rc)))
            f0s.append(sr / (off + min_lag))
            f0_pos.append(idx / max(1, len(ens) - 1))
    if not hnrs:
        return -50.0
    mean_hnr = float(np.mean(hnrs))

    jumps = 0.0
    if len(f0s) >= 3:
        st_diffs = [abs(12.0 * math.log2(f0s[k] / f0s[k - 1])) for k in range(1, len(f0s))]
        jumps = 1.5 * (sum(1 for d in st_diffs if d > 4.0) / len(st_diffs))

    rms_all = float(np.sqrt(np.mean(raw ** 2))) + 1e-9
    crest = float(np.max(np.abs(raw))) / rms_all
    click_pen = max(0.0, (crest - 10.0) * 0.25)

    a_start, a_end = bd.estimate_active_bounds(raw, sr)
    active_sec = max(0.0, (a_end - a_start) / sr)
    dur_pen = 0.0
    if phoneme_count >= 8:
        min_exp = phoneme_count * 0.036 * length_scale
        if active_sec < min_exp:
            dur_pen = 30.0 + 50.0 * (min_exp - active_sec)

    tail_len = int(0.200 * sr)
    tail_seg = raw[max(a_start, a_end - tail_len) : a_end + 1]
    sp_rms = bd.rms_speech(raw[a_start : a_end + 1]) + 1e-9
    tail_ratio = (float(np.sqrt(np.mean(tail_seg ** 2))) if len(tail_seg) else 0.0) / sp_rms
    tail_pen = 12.0 * (0.14 - tail_ratio) / 0.14 if tail_ratio < 0.14 else 0.0

    f0_sm = bd._median3(f0s)
    tail_f0s = [f for f, p in zip(f0_sm, f0_pos) if p >= 0.65]
    tail_f0_pen = 0.0
    if tail_f0s and min(tail_f0s) < tail_floor_hz:
        tail_f0_pen = 0.8 * (tail_floor_hz - min(tail_f0s))

    mel_bonus = 0.0
    if len(f0_sm) >= 5:
        med = float(np.median(f0_sm))
        mel_st = float(np.std(12.0 * np.log2(np.array(f0_sm) / med)))
        mel_bonus = 1.1 * min(mel_st, 3.6) - 0.6 * max(0.0, mel_st - 4.2)

    return mean_hnr - jumps - click_pen - dur_pen - tail_pen - tail_f0_pen + mel_bonus


def shift_pitch_keep_formants(
    x: np.ndarray,
    sr: int,
    pitch_floor: float,
    pitch_ceiling: float,
    target_f0_med: float,
    formant_ratio: float = 1.0,
    pitch_range_factor: float = 1.08,
) -> np.ndarray:
    """Shift pitch via Praat PSOLA Change gender while preserving natural formants (formant_ratio=1.0)."""
    if len(x) < int(0.15 * sr) or target_f0_med <= 0:
        return x
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    out_snd = praat_call(
        snd,
        "Change gender",
        pitch_floor,
        pitch_ceiling,
        formant_ratio,
        target_f0_med,
        pitch_range_factor,
        1.0,  # duration factor = 1.0 (DO NOT slow down!)
    )
    y = out_snd.values[0].astype(np.float32)
    return y if len(y) > 0 and np.all(np.isfinite(y)) else x


def master_voice(
    raw: np.ndarray,
    sr: int,
    *,
    is_male: bool,
    target_f0_med: float = 0.0,
    formant_ratio: float = 1.0,
    pitch_range_factor: float = 1.08,
    focus_positions: list[float] | None = None,
    apply_eq: bool = True,
    pad_ms: int = 60,
    target_dbfs: float = -19.0,
) -> np.ndarray:
    if len(raw) == 0:
        return raw
    x = raw.copy()

    # Formant-preserving pitch shift (never slowing audio!)
    if target_f0_med > 0:
        pf = 55.0 if is_male else 110.0
        pc = 260.0 if is_male else 380.0
        x = shift_pitch_keep_formants(x, sr, pf, pc, target_f0_med, formant_ratio, pitch_range_factor)

    # 3 ms raw-edge de-click taper BEFORE padding
    declick = min(max(1, int(0.003 * sr)), len(x) // 4)
    if declick > 0:
        r3 = np.linspace(0.0, 1.0, declick, dtype=np.float32)
        x[:declick] *= r3
        x[-declick:] *= r3[::-1]

    pad_n = int(pad_ms * sr / 1000.0)
    if pad_n > 0:
        x = np.pad(x, (pad_n, pad_n), mode="constant")

    if apply_eq:
        if is_male:
            # Legendary radio narrator: warm chest, NO boxiness, crisp close mic, ZERO ambience
            x = bd.biquad(x, bd.high_pass(65.0, sr))
            x = bd.biquad(x, bd.peak_eq(125.0, 1.0, 2.4, sr))
            x = bd.biquad(x, bd.peak_eq(380.0, 1.1, -2.6, sr))
            x = bd.biquad(x, bd.peak_eq(3150.0, 1.0, -0.8, sr))
        else:
            # Reed-flute golden female: clean HPF, subtle warmth, anti-boxiness, crisp close mic
            x = bd.biquad(x, bd.high_pass(90.0, sr))
            x = bd.biquad(x, bd.peak_eq(210.0, 1.1, 1.8, sr))
            x = bd.biquad(x, bd.peak_eq(420.0, 1.1, -2.0, sr))
            x = bd.biquad(x, bd.peak_eq(3150.0, 1.0, -0.8, sr))

        if focus_positions:
            bd.apply_focus_emphasis(x, sr, focus_positions, 1.4)
        bd.gated_dynamics(x, sr)

    rms = bd.rms_speech(x)
    if rms > 1e-5:
        target = 10.0 ** (target_dbfs / 20.0)
        g = min(12.0, target / rms)
        sc = x * g
        a = np.abs(sc)
        x = np.where(a <= 0.80, sc, np.sign(sc) * (0.80 + 0.18 * (1.0 - np.exp(-(a - 0.80) / 0.18))))

    fade_n = min(max(1, int(0.015 * sr)), len(x) // 4)
    if fade_n > 0:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        x[:fade_n] *= ramp
        x[-fade_n:] *= ramp[::-1]
    return x.astype(np.float32)


def compute_pause(chunk: dict, idx: int, scale: float = 1.0, pad_ms: int = 60) -> int:
    if chunk["is_end"]:
        return 0
    brk = chunk["break_after"]
    lb = min(1.0, len(chunk["text"]) / 130.0)
    if brk == "CLAUSE":
        base = 170 + int(50 * lb)
    elif brk == "PERIOD":
        base = 440 + int(90 * lb)
    elif brk in ("QUESTION", "EXCLAMATION"):
        base = 490 + int(70 * lb)
    elif brk == "ELLIPSIS":
        base = 560
    elif brk == "PARAGRAPH":
        base = 790 + int(60 * lb)
    else:
        base = 440
    h = int(hashlib.md5(f"{idx}:{chunk['text']}".encode("utf-8")).hexdigest()[:8], 16)
    jitter = 0.86 + (h % 29) * 0.01
    target_total = max(140, int(round(base * scale * jitter)))
    return max(40, target_total - 2 * pad_ms)


def asr_check(wav: np.ndarray, sr: int, wm) -> tuple[str, list]:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-ar", "16000", "-f", "f32le", "-"],
        input=wav.astype(np.float32).tobytes(),
        capture_output=True,
        check=True,
    )
    a16 = np.frombuffer(proc.stdout, dtype=np.float32)
    segs, _ = wm.transcribe(a16, language="es", beam_size=5, vad_filter=False)
    hyp = " ".join(s.text.strip() for s in segs)
    # Normalize "10" -> "diez" for fair word comparison
    hyp_norm = re.sub(r"\b10\b", "diez", hyp.lower())
    ref_w = re.findall(r"[a-záéíóúüñ]+", bd.PASSAGE.lower())
    hyp_w = re.findall(r"[a-záéíóúüñ]+", hyp_norm)
    sm = SequenceMatcher(None, ref_w, hyp_w)
    diffs = [(t, " ".join(ref_w[i1:i2]), " ".join(hyp_w[j1:j2])) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
    return hyp, diffs


def measure_full(label: str, wav: np.ndarray, sent_wavs: list, sent_texts: list, sr: int, synth_sec: float, is_male: bool, wm) -> dict:
    dur = len(wav) / sr
    wpm = len(bd.PASSAGE.split()) / (dur / 60.0)
    pf = 50.0 if is_male else 65.0
    pc = 260.0 if is_male else 350.0
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    p = snd.to_pitch(time_step=0.01, pitch_floor=pf, pitch_ceiling=pc)
    f0 = p.selected_array["frequency"]
    v = f0 > 0
    fv = f0[v]
    f0_med = float(np.median(fv)) if len(fv) else 0.0
    mel_st = float(np.std(12.0 * np.log2(fv / f0_med))) if len(fv) else 0.0
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=pf)
    hv = harm.values[0]
    ml = min(len(hv), len(v))
    h_voiced = hv[:ml][v[:ml] & (hv[:ml] > -200.0)]
    hnr_cc = float(np.mean(h_voiced)) if len(h_voiced) else 0.0

    # Pauses
    sp_rms = bd.rms_speech(wav)
    win = int(0.010 * sr)
    fr = np.array([float(np.sqrt(np.mean(wav[i*win:(i+1)*win]**2))) for i in range(len(wav)//win)])
    is_sil = fr < sp_rms * (10.0 ** (-38.0 / 20.0))
    ns = np.where(~is_sil)[0]
    pauses = []
    if len(ns):
        cur = 0
        for fl in is_sil[ns[0]:ns[-1]+1]:
            if fl:
                cur += 1
            else:
                if cur * 0.010 >= 0.12:
                    pauses.append(cur * 0.010)
                cur = 0
    pm = float(np.mean(pauses)) if pauses else 0.0
    pcv = float(np.std(pauses) / pm) if pauses else 0.0

    # 2-5 kHz & Box 300-500 Hz
    fft_n = 1024
    hann = np.hanning(fft_n)
    freqs = np.fft.rfftfreq(fft_n, 1.0 / sr)
    bl = (freqs >= 200.0) & (freqs <= 2000.0)
    bh = (freqs >= 2000.0) & (freqs <= min(5000.0, sr * 0.48))
    bbox = (freqs >= 300.0) & (freqs <= 500.0)
    bmid = (freqs >= 500.0) & (freqs <= 1000.0)
    el = eh = eb = em = 0.0
    for i in range(0, max(1, len(wav) - fft_n), 256):
        seg = wav[i : i + fft_n]
        if len(seg) < fft_n or float(np.sqrt(np.mean(seg ** 2))) < sp_rms * 0.25:
            continue
        spec = np.abs(np.fft.rfft(seg * hann)) ** 2
        el += float(np.sum(spec[bl]))
        eh += float(np.sum(spec[bh]))
        eb += float(np.sum(spec[bbox]))
        em += float(np.sum(spec[bmid]))
    r25 = 10.0 * math.log10(max(eh, 1e-12) / max(el, 1e-12))
    rbox = 10.0 * math.log10(max(eb, 1e-12) / max(em, 1e-12))

    # Per-sentence F0
    sent_stats = []
    sent_dbs = []
    for sw, txt in zip(sent_wavs, sent_texts):
        sent_dbs.append(20.0 * math.log10(max(bd.rms_speech(sw), 1e-9)))
        ss = parselmouth.Sound(sw.astype(np.float64), sampling_frequency=sr)
        sf0 = ss.to_pitch(time_step=0.01, pitch_floor=pf, pitch_ceiling=pc).selected_array["frequency"]
        sv = sf0[sf0 > 0]
        if len(sv):
            tail = sv[int(len(sv) * 0.70):] if len(sv) > 6 else sv
            sent_stats.append({
                "text": txt[:48],
                "med": round(float(np.median(sv)), 1),
                "p05": round(float(np.percentile(sv, 5)), 1),
                "min": round(float(sv.min()), 1),
                "tail_min": round(float(tail.min()), 1),
                "mel_st": round(float(np.std(12.0 * np.log2(sv / np.median(sv)))), 2),
            })

    hyp, diffs = asr_check(wav, sr, wm)
    return {
        "label": label,
        "sr": sr,
        "dur": round(dur, 2),
        "synth_sec": round(synth_sec, 2),
        "rtf": round(synth_sec / max(dur, 1e-6), 3),
        "ppm": round(wpm, 1),
        "f0_med": round(f0_med, 1),
        "f0_p05": round(float(np.percentile(fv, 5)) if len(fv) else 0.0, 1),
        "f0_min": round(float(fv.min()) if len(fv) else 0.0, 1),
        "mel_st": round(mel_st, 2),
        "hnr_cc": round(hnr_cc, 2),
        "pause_mean": round(pm, 2),
        "pause_cv": round(pcv, 2),
        "ratio_2_5": round(r25, 2),
        "ratio_box": round(rbox, 2),
        "vol_sd": round(float(np.std(sent_dbs)) if len(sent_dbs) > 1 else 0.0, 2),
        "asr_diffs_count": len(diffs),
        "asr_diffs": diffs,
        "sent_stats": sent_stats,
    }


def measure_sz(sess, input_names, id_map, sid, sr: int, lex: dict, noise_scale: float, length_scale: float, noise_w: float, is_male: bool, target_f0_med: float = 0.0, formant_ratio: float = 1.0, apply_eq: bool = False, keep_secondary: bool = False):
    upper = min(10000.0, sr * 0.48)
    win = int(0.025 * sr)
    hop = int(0.005 * sr)
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    band = (freqs >= 4000.0) & (freqs <= upper)

    def sib_db(w):
        es = [float(np.mean((np.abs(np.fft.rfft(w[i : i + win] * hann)) ** 2)[band])) for i in range(0, max(1, len(w) - win), hop)]
        return 10.0 * math.log10(max(float(np.percentile(es, 98)), 1e-12)) if es else -100.0

    passed = 0
    deltas = []
    pairs = []
    for ws, wz in bd.MINIMAL_PAIRS:
        rs, _ = synth_once(sess, input_names, id_map, sid, ws, lex, noise_scale, length_scale, noise_w, keep_secondary=keep_secondary)
        rz, _ = synth_once(sess, input_names, id_map, sid, wz, lex, noise_scale, length_scale, noise_w, keep_secondary=keep_secondary)
        if apply_eq or target_f0_med > 0:
            rs = master_voice(rs, sr, is_male=is_male, target_f0_med=target_f0_med, formant_ratio=formant_ratio, apply_eq=apply_eq)
            rz = master_voice(rz, sr, is_male=is_male, target_f0_med=target_f0_med, formant_ratio=formant_ratio, apply_eq=apply_eq)
        d = sib_db(rs) - sib_db(rz)
        deltas.append(d)
        if d >= 4.0:
            passed += 1
        pairs.append((ws, wz, round(float(d), 2)))
    return {
        "passed": passed,
        "min_db": round(float(min(deltas)), 2),
        "mean_db": round(float(np.mean(deltas)), 2),
        "band": f"4000-{int(upper)}Hz",
        "pairs": pairs,
    }


def run_piper_audit(key: str, wm, *, takes: int = 1, noise_scale: float = 0.50, length_scale: float = 1.0, noise_w: float = 0.333, is_male: bool = True, master: bool = False, target_f0_med: float = 0.0, formant_ratio: float = 1.0, pitch_range_factor: float = 1.08, pause_scale: float = 1.0, keep_secondary: bool = False, export_mp3: Path | None = None):
    sess, id_map, sr, sid, input_names, cfg = load_model(key)
    lex = bd.load_lexicon()
    chunks = bd.split_into_reading_chunks(bd.PASSAGE, deleite_clause_split=True)

    t_onnx_score = 0.0
    parts, sent_wavs, sent_texts = [], [], []
    for idx, ch in enumerate(chunks):
        best_raw, best_sc = None, -1e9
        ts0 = time.perf_counter()
        for _ in range(takes):
            raw, ph_n = synth_once(sess, input_names, id_map, sid, ch["text"], lex, noise_scale, length_scale, noise_w, keep_secondary=keep_secondary)
            if takes > 1:
                if is_male:
                    sc = score_take_range(raw, sr, ph_n, length_scale, 55.0, 250.0, 72.0)
                else:
                    sc = score_take_range(raw, sr, ph_n, length_scale, 110.0, 360.0, 145.0)
            else:
                sc = 0.0
            if sc > best_sc or best_raw is None:
                best_sc, best_raw = sc, raw
        t_onnx_score += time.perf_counter() - ts0

        if master:
            fp = bd.find_focus_positions(ch["text"])
            proc = master_voice(
                best_raw, sr,
                is_male=is_male,
                target_f0_med=target_f0_med,
                formant_ratio=formant_ratio,
                pitch_range_factor=pitch_range_factor,
                focus_positions=fp,
                apply_eq=True,
                pad_ms=60,
            )
            p_ms = compute_pause(ch, idx, scale=pause_scale, pad_ms=60)
        else:
            proc = master_voice(best_raw, sr, is_male=is_male, target_f0_med=0.0, apply_eq=False, pad_ms=0)
            p_ms = compute_pause(ch, idx, scale=pause_scale, pad_ms=0)

        parts.append(proc)
        sent_wavs.append(proc)
        sent_texts.append(ch["text"])
        if p_ms > 0:
            parts.append(np.zeros(int(sr * p_ms / 1000.0), dtype=np.float32))

    full_wav = np.concatenate(parts)
    m = measure_full(f"{key}_{'master' if master else 'raw'}", full_wav, sent_wavs, sent_texts, sr, t_onnx_score, is_male, wm)
    sz = measure_sz(sess, input_names, id_map, sid, sr, lex, noise_scale, length_scale, noise_w, is_male, target_f0_med=target_f0_med if master else 0.0, formant_ratio=formant_ratio, apply_eq=master, keep_secondary=keep_secondary)
    m["sz"] = sz
    m["license"] = MODELS[key]["license"]

    print(
        f"[{m['label']:20s}] sr={sr}Hz | ppm={m['ppm']:5.1f} | F0={m['f0_med']:5.1f}Hz (p05={m['f0_p05']:5.1f}, min={m['f0_min']:5.1f}) | "
        f"Mel={m['mel_st']:.2f}st | HNR={m['hnr_cc']:.2f}dB | Pausa={m['pause_mean']:.2f}s CV={m['pause_cv']:.2f} | "
        f"2-5k={m['ratio_2_5']:+.2f} Box={m['ratio_box']:+.2f} | s/z={sz['passed']}/12 ({sz['min_db']:+.1f}/{sz['mean_db']:+.1f}) | "
        f"ASR_err={m['asr_diffs_count']} | RTF*={m['rtf']:.3f}"
    )
    if m["asr_diffs"]:
        print(f"    ASR diffs: {m['asr_diffs']}")

    if export_mp3 is not None:
        export_mp3.parent.mkdir(parents=True, exist_ok=True)
        wav_tmp = SCRATCH_OUT / (export_mp3.stem + ".wav")
        wav_tmp.parent.mkdir(parents=True, exist_ok=True)
        bd.save_wav(wav_tmp, full_wav, sr)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_tmp), "-codec:a", "libmp3lame", "-b:a", "192k", str(export_mp3)],
            check=True,
        )
        print(f"    -> Exported {export_mp3} ({export_mp3.stat().st_size} bytes)")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-n1b", action="store_true", help="Genera solo N1b_garganta_piper.mp3 conservando ˌ, noise_scale=0.45, noise_w=0.35")
    args = ap.parse_args()

    from faster_whisper import WhisperModel
    wm = WhisperModel("small", device="cpu", compute_type="int8")
    SCRATCH_OUT.mkdir(parents=True, exist_ok=True)
    MUESTRAS_NUEVA.mkdir(parents=True, exist_ok=True)

    if args.only_n1b:
        print("=== N1b · GARGANTA (Camino A corregido: CON ˌ, noise_scale=0.45, noise_w=0.35) ===")
        res = run_piper_audit(
            "sharvard_m", wm,
            takes=4,
            noise_scale=0.45,
            length_scale=0.98,
            noise_w=0.35,
            is_male=True,
            master=True,
            target_f0_med=106.0,
            formant_ratio=1.0,
            pitch_range_factor=1.12,
            pause_scale=0.84,
            keep_secondary=True,
            export_mp3=MUESTRAS_NUEVA / "N1b_garganta_piper.mp3",
        )
        res["params"] = {
            "base": "es_ES-sharvard-medium (sid=0)",
            "keep_secondary_stress": True,
            "secondary_stress_id": 121,
            "noise_scale": 0.45,
            "noise_w": 0.35,
            "length_scale": 0.98,
            "takes": 4,
            "target_f0_med": 106.0,
            "formant_ratio": 1.0,
        }
        out_p = SCRATCH_OUT / "n1b_report.json"
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {out_p}")
        return

    report = {"raw_audit": {}, "final_samples": {}}

    print("=== 1. AUDITORÍA EN CRUDO DE TODAS LAS VOCES PIPER es_ES ===")
    for key, ls, nw, ns, is_m in [
        ("davefx", 1.0, 0.333, 0.50, True),
        ("sharvard_m", 1.0, 0.50, 0.55, True),
        ("mls_10246", 1.0, 0.50, 0.55, False),
        ("mls_9972", 1.0, 0.50, 0.55, False),
    ]:
        report["raw_audit"][key] = run_piper_audit(
            key, wm, takes=1, noise_scale=ns, length_scale=ls, noise_w=nw, is_male=is_m, master=False
        )

    # Check if mls_10246 or mls_9972 is male or female!
    for key in ["mls_10246", "mls_9972"]:
        f0 = report["raw_audit"][key]["f0_med"]
        gender = "FEMALE" if f0 >= 165.0 else "MALE"
        print(f"  -> Gender check {key}: F0 median = {f0:.1f} Hz => {gender}")

    # Pick best male base for GARGANTA (prioritize s/z >= 10/12, fewer ASR diffs, HNR)
    male_keys = ["davefx", "sharvard_m"]
    best_male = max(
        male_keys,
        key=lambda k: (
            report["raw_audit"][k]["sz"]["passed"] >= 11,
            report["raw_audit"][k]["sz"]["passed"],
            -report["raw_audit"][k]["asr_diffs_count"],
            report["raw_audit"][k]["hnr_cc"],
        ),
    )
    bm_f0 = report["raw_audit"][best_male]["f0_med"]
    # Deep legendary baritone: gentle formant-preserving shift down ~8-12% into ~98-105 Hz range if needed
    target_male_f0 = min(bm_f0 * 0.90, 106.0) if bm_f0 > 112.0 else max(92.0, bm_f0 * 0.96)
    print(f"\n=== 2. VOZ 1 · GARGANTA (Camino A) -> base={best_male} (F0={bm_f0:.1f}Hz -> target={target_male_f0:.1f}Hz, formantes=1.0) ===")
    report["final_samples"]["N1_garganta_piper"] = run_piper_audit(
        best_male, wm,
        takes=4,
        noise_scale=0.56,
        length_scale=0.98,   # brisk, fluid, controlled radio narration (~155-165 ppm)
        noise_w=0.48,
        is_male=True,
        master=True,
        target_f0_med=target_male_f0,
        formant_ratio=1.0,   # preserve natural formants!
        pitch_range_factor=1.12,
        pause_scale=0.84,
        export_mp3=MUESTRAS_NUEVA / "N1_garganta_piper.mp3",
    )
    report["garganta_base_chosen"] = best_male

    # Check if there is ANY usable female Castilian Piper voice other than Valeria (sharvard sid=1)
    fem_candidates = [
        k for k in ["mls_10246", "mls_9972"]
        if report["raw_audit"][k]["f0_med"] >= 165.0 and report["raw_audit"][k]["sz"]["passed"] >= 10
    ]
    if fem_candidates:
        best_fem = max(
            fem_candidates,
            key=lambda k: (
                report["raw_audit"][k]["sz"]["passed"],
                -report["raw_audit"][k]["asr_diffs_count"],
                report["raw_audit"][k]["hnr_cc"],
            ),
        )
        bf_f0 = report["raw_audit"][best_fem]["f0_med"]
        # Gentle golden reed-flute tuning preserving formants
        target_fem_f0 = min(max(bf_f0 * 1.03, 185.0), 215.0)
        print(f"\n=== 3. VOZ 2 · VIBRATO (Camino A) -> base={best_fem} (F0={bf_f0:.1f}Hz -> target={target_fem_f0:.1f}Hz, formantes=1.0) ===")
        report["final_samples"]["N3_vibrato_piper"] = run_piper_audit(
            best_fem, wm,
            takes=4,
            noise_scale=0.58,
            length_scale=1.04,
            noise_w=0.48,
            is_male=False,
            master=True,
            target_f0_med=target_fem_f0,
            formant_ratio=1.0,
            pitch_range_factor=1.12,
            pause_scale=0.96,
            export_mp3=MUESTRAS_NUEVA / "N3_vibrato_piper.mp3",
        )
        report["vibrato_base_chosen"] = best_fem
    else:
        print("\n=== 3. VOZ 2 · VIBRATO (Camino A): NO hay otra locutora femenina es_ES libre en Piper con s/z >= 10/12. ===")
        report["vibrato_base_chosen"] = None

    rep_path = SCRATCH_OUT / "piper_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReport saved to {rep_path}")


if __name__ == "__main__":
    main()
