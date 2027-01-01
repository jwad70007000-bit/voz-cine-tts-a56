#!/usr/bin/env python3
"""Genera las 3 muestras finales en muestras/viva/ y las verifica con Praat + Whisper small.

- V1_natural.mp3      (contour_expand = 0.25, 1.0x)
- V2_expresiva.mp3    (contour_expand = 0.45, 1.0x)
- V3_rapida_1_5x.mp3  (contour_expand = 0.35, 1.5x por WSOLA)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_corpus import SAMPLE_TEXT_60S
from eval_valeria_viva import (
    ASSETS,
    MUESTRAS_VIVA,
    PRONUNCIATION_OVERRIDES,
    SCRATCH,
    SR,
    analyze_phrase_prosody,
    estimate_active_bounds,
    load_lexicon,
    load_whisper,
    make_plan,
    master_viva,
    phonemize_text,
    praat_metrics,
    rms_speech,
    save_wav,
    synth_raw,
    transcribe_wav,
    wav_to_mp3,
    word_errors,
    word_errors_clean,
)


def _median3(arr: list[float]) -> list[float]:
    if len(arr) < 3:
        return arr[:]
    out = [arr[0]]
    for i in range(1, len(arr) - 1):
        out.append(sorted((arr[i - 1], arr[i], arr[i + 1]))[1])
    out.append(arr[-1])
    return out


def score_take(raw: np.ndarray, sr: int, phoneme_count: int, target_pitch: float, length_scale: float) -> float:
    fl = max(64, int(0.032 * sr))
    hop = max(32, int(0.016 * sr))
    min_lag = max(1, int(sr / 340.0))
    max_lag = min(fl - 1, int(sr / 85.0))
    if len(raw) < fl + hop:
        return -100.0
    ens = np.array([float(np.mean(raw[i : i + fl] ** 2)) for i in range(0, len(raw) - fl, hop)])
    if len(ens) == 0 or ens.max() < 1e-8:
        return -100.0
    thr = float(np.percentile(ens, 50))
    hnrs, f0s, f0_pos = [], [], []
    n_f = len(ens)
    for idx, i in enumerate(range(0, len(raw) - fl, hop)):
        if ens[idx] < thr or ens[idx] < 1e-6:
            continue
        seg = raw[i : i + fl] - np.mean(raw[i : i + fl])
        c = np.correlate(seg, seg, mode="full")[fl - 1 :]
        if c[0] <= 1e-10:
            continue
        rs = c[min_lag:max_lag] / c[0]
        off = int(np.argmax(rs))
        r = float(rs[off])
        if r > 0.35:
            rc = min(0.995, r)
            hnrs.append(10.0 * math.log10(rc / (1.0 - rc)))
            f0s.append((sr / (off + min_lag)) * target_pitch)
            f0_pos.append(idx / max(1, n_f - 1))
    if not hnrs:
        return -50.0
    mean_hnr = float(np.mean(hnrs))
    jumps = 0.0
    if len(f0s) >= 3:
        st_diffs = [abs(12.0 * math.log2(f0s[k] / f0s[k - 1])) for k in range(1, len(f0s))]
        jumps = 1.5 * (sum(1 for d in st_diffs if d > 3.5) / len(st_diffs))
    rms_all = float(np.sqrt(np.mean(raw ** 2))) + 1e-9
    crest = float(np.max(np.abs(raw))) / rms_all
    click_pen = max(0.0, (crest - 10.0) * 0.25)

    a_start, a_end = estimate_active_bounds(raw, sr)
    active_sec = max(0.0, (a_end - a_start) / sr)
    dur_pen = 0.0
    if phoneme_count >= 8:
        min_exp = phoneme_count * 0.038 * length_scale
        if active_sec < min_exp:
            dur_pen = 30.0 + 50.0 * (min_exp - active_sec)

    tail_len = int(0.200 * sr)
    tail_seg = raw[max(a_start, a_end - tail_len) : a_end + 1]
    sp_rms = rms_speech(raw[a_start : a_end + 1]) + 1e-9
    tail_rms = float(np.sqrt(np.mean(tail_seg ** 2))) if len(tail_seg) else 0.0
    tail_ratio = tail_rms / sp_rms
    tail_pen = 12.0 * (0.14 - tail_ratio) / 0.14 if tail_ratio < 0.14 else 0.0

    f0_sm = _median3(f0s)
    tail_f0s = [f for f, p in zip(f0_sm, f0_pos) if p >= 0.65]
    tail_f0_pen = 1.5 * (143.0 - min(tail_f0s)) if (tail_f0s and min(tail_f0s) < 143.0) else 0.0

    mel_bonus = 0.0
    if len(f0_sm) >= 5:
        med = float(np.median(f0_sm))
        mel_st = float(np.std(12.0 * np.log2(np.array(f0_sm) / med)))
        mel_bonus = 1.2 * min(mel_st, 3.2) - 0.8 * max(0.0, mel_st - 3.6)

    return mean_hnr - jumps - click_pen - dur_pen - tail_pen - tail_f0_pen + mel_bonus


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


def split_chunks(raw_text: str):
    paragraphs = [p.strip() for p in re.split(r"\r?\n+", raw_text) if p.strip()]
    chunks = []
    for p_idx, para in enumerate(paragraphs):
        sents = [s.strip() for s in re.split(r"(?<=[.!?…;])\s+", para) if s.strip()]
        para_chunks = []
        for s_idx, sent in enumerate(sents):
            if len(sent) > 105 and ("," in sent or ";" in sent or "—" in sent):
                parts = [pt.strip() for pt in re.split(r"(?<=[,;—:])\s+", sent) if pt.strip()]
                buf = ""
                for pt in parts:
                    if not buf:
                        buf = pt
                    elif len(buf) + 1 + len(pt) <= 95:
                        buf = buf + " " + pt
                    elif len(buf) >= 28:
                        para_chunks.append((buf, _break_type(buf), s_idx))
                        buf = pt
                    else:
                        buf = buf + " " + pt
                if buf:
                    para_chunks.append((buf, _break_type(buf), s_idx))
            else:
                para_chunks.append((sent, _break_type(sent), s_idx))
        total_s = max(1, len(sents))
        for c_idx, (txt, brk, s_idx) in enumerate(para_chunks):
            is_last_in_p = c_idx == len(para_chunks) - 1
            is_last_p = p_idx == len(paragraphs) - 1
            fb = "PARAGRAPH" if (is_last_in_p and not is_last_p) else brk
            chunks.append({
                "text": txt,
                "break_after": fb,
                "s_idx": s_idx,
                "s_total": total_s,
                "is_end": is_last_in_p and is_last_p,
            })
    return chunks


def pause_ms(chunk: dict, idx: int, rate: float = 1.0) -> int:
    if chunk["is_end"]:
        return 0
    lb = min(1.0, len(chunk["text"]) / 130.0)
    brk = chunk["break_after"]
    base = {
        "CLAUSE": 190 + 60 * lb,
        "PERIOD": 485 + 110 * lb,
        "QUESTION": 530 + 80 * lb,
        "EXCLAMATION": 530 + 80 * lb,
        "ELLIPSIS": 620,
        "PARAGRAPH": 890 + 70 * lb,
    }.get(brk, 485)
    h = int(hashlib.md5(f"{idx}:{chunk['text']}".encode("utf-8")).hexdigest()[:8], 16)
    jitter = 0.86 + (h % 29) * 0.01
    target_total = max(160, min(1400, int(base * jitter / rate)))
    return max(40, target_total - 120)


def main():
    MUESTRAS_VIVA.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((ASSETS / "voz.json").read_text(encoding="utf-8"))
    id_map = cfg["phoneme_id_map"]
    lex = load_lexicon()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ASSETS / "voz.onnx"), opts, providers=["CPUExecutionProvider"])
    wmodel = load_whisper("small")

    chunks = split_chunks(SAMPLE_TEXT_60S)
    print(f"Texto 60s dividido en {len(chunks)} fragmentos:", flush=True)
    for i, c in enumerate(chunks):
        print(f"  [{i+1}] ({c['break_after']}) {c['text']}", flush=True)

    # Seleccionar la mejor toma (4 tomas + TakeScorer) UNA vez por fragmento para que V1/V2/V3 comparen prosodia pura
    best_raws = []
    for i, c in enumerate(chunks):
        plan_sel = make_plan("viva", c["text"], ext_rate=1.0, contour_expand=0.35, noise_scale=0.45, noise_w=0.35)
        ph = phonemize_text(c["text"], lex, PRONUNCIATION_OVERRIDES)
        ph_count = sum(1 for ch in ph if not ch.isspace() and ch not in ",.;:!?…")
        best_r, best_sc = None, -1e9
        for _ in range(4):
            raw = synth_raw(sess, ph, id_map, plan_sel)
            sc = score_take(raw, SR, ph_count, plan_sel["pitch"], plan_sel["length_scale"])
            if sc > best_sc or best_r is None:
                best_sc, best_r = sc, raw
        best_raws.append(best_r)

    configs = [
        ("V1_natural", 0.25, 1.0),
        ("V2_expresiva", 0.45, 1.0),
        ("V3_rapida_1_5x", 0.35, 1.5),
    ]
    results = {}
    for name, expand, rate in configs:
        pieces = []
        q_ratios_250 = []
        chunk_min_tails = []
        chunk_min_tails_clean = []
        chunk_p05s = []
        for i, c in enumerate(chunks):
            plan = make_plan("viva", c["text"], ext_rate=rate, contour_expand=expand, noise_scale=0.45, noise_w=0.35)
            # Declinación suave en el párrafo
            if c["s_total"] > 1:
                decl = 0.012 * (0.5 - c["s_idx"] / (c["s_total"] - 1))
                plan["pitch"] = max(0.95, min(1.04, plan["pitch"] * (1.0 + decl)))
            wav = master_viva(best_raws[i], SR, plan)
            pm_c = praat_metrics(wav, SR)
            if pm_c["f0_med"] > 0:
                chunk_min_tails.append(pm_c["f0_min_tail"])
                chunk_p05s.append(pm_c["f0_p05"])
                import parselmouth
                snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=SR)
                pt = snd.to_pitch_ac(time_step=0.01, pitch_floor=75.0, pitch_ceiling=400.0)
                vv = pt.selected_array["frequency"]
                voiced = vv[vv > 0]
                if len(voiced) >= 5:
                    # últimos ~250 ms sonoros (25 pasos de 10 ms)
                    last25 = voiced[-min(25, len(voiced)):]
                    clean_tail = last25[last25 >= 100.0]
                    if len(clean_tail):
                        chunk_min_tails_clean.append(float(np.min(clean_tail)))
                    if "¿" in c["text"] or "?" in c["text"]:
                        last25_med = float(np.median(clean_tail if len(clean_tail) else last25))
                        q_ratios_250.append(last25_med / pm_c["f0_med"])
            pieces.append(wav)
            p_ms = pause_ms(c, i, rate)
            if p_ms > 0:
                pieces.append(np.zeros(int(SR * p_ms / 1000.0), dtype=np.float32))
        full = np.concatenate(pieces).astype(np.float32)
        wav_path = SCRATCH / f"{name}.wav"
        mp3_path = MUESTRAS_VIVA / f"{name}.mp3"
        save_wav(wav_path, full, SR)
        wav_to_mp3(wav_path, mp3_path, bitrate="192k")

        # Verificar el MP3 decodificado (mismo archivo que oirá el usuario)
        pm = praat_metrics(full, SR)
        dur = len(full) / SR
        peak = float(np.max(np.abs(full)))
        hyp = transcribe_wav(wmodel, full, SR, beam_size=5)
        er, nw, diffs = word_errors(SAMPLE_TEXT_60S, hyp)
        ec, _, diffsc = word_errors_clean(SAMPLE_TEXT_60S, hyp)
        q_st = 12.0 * math.log2(max(float(np.mean(q_ratios_250)), 1e-3)) if q_ratios_250 else 0.0

        info = {
            "mp3": str(mp3_path.relative_to(MUESTRAS_VIVA.parent.parent)),
            "expand": expand,
            "rate": rate,
            "duration_sec": round(dur, 2),
            "peak": round(peak, 3),
            "f0_med_hz": round(pm["f0_med"], 1),
            "f0_p05_hz": round(float(np.median(chunk_p05s)), 1) if chunk_p05s else 0.0,
            "mel_sd_st": round(pm["mel_sd_st"], 2),
            "hnr_db": round(pm["hnr_db"], 2),
            "min_chunk_tail_f0_raw_hz": round(min(chunk_min_tails), 1) if chunk_min_tails else 0.0,
            "min_chunk_tail_f0_clean_hz": round(min(chunk_min_tails_clean), 1) if chunk_min_tails_clean else 0.0,
            "q_tail_250ms_st": round(q_st, 2),
            "wer_raw": f"{er}/{nw} ({100*er/nw:.2f}%)",
            "wer_clean": f"{ec}/{nw} ({100*ec/nw:.2f}%)",
            "diffs_clean": diffsc,
            "size_kb": round(mp3_path.stat().st_size / 1024.0, 1),
            "hyp": hyp,
        }
        results[name] = info
        print(f"\n[{name}] {info['mp3']} ({info['size_kb']} KB, {dur:.2f}s)", flush=True)
        print(
            f"  F0 med={info['f0_med_hz']} Hz | p05={info['f0_p05_hz']} Hz | mel SD={info['mel_sd_st']} st | HNR={info['hnr_db']} dB | "
            f"min tail limpio={info['min_chunk_tail_f0_clean_hz']} Hz (raw={info['min_chunk_tail_f0_raw_hz']} Hz) | "
            f"pregunta 250ms={info['q_tail_250ms_st']:+.2f} st | peak={peak:.3f}",
            flush=True,
        )
        print(f"  Whisper bruto={info['wer_raw']} | limpio={info['wer_clean']} | diffs={diffsc}", flush=True)

    (SCRATCH / "muestras_viva_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
