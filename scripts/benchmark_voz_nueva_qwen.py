#!/usr/bin/env python3
"""Camino B (calidad alta): Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign + Base (Apache 2.0).

Diseña dos voces nuevas ÚNICAMENTE a partir de la descripción de texto
(sin audio de ElevenLabs ni clonación de personas reales):
  - VOZ 1 · GARGANTA: hombre 40-50 años, castellano de Madrid, barítono grave y sedoso.
  - VOZ 2 · VIBRATO: mujer ~35 años, castellano peninsular, timbre dorado de flauta de caña
    (sin quiebro en lectura normal; ejemplo aparte de 1 frase en N4_vibrato_quiebro.mp3).

Para mantener exactamente la misma voz en todas las frases y pares mínimos s/z,
VoiceDesign genera 3 intentos con semillas fijas (101, 202, 303), elige el mejor,
guarda su audio y semilla en `muestras/nueva/qwen_semillas.json`, y bloquea esa
voz sintética propia mediante Qwen3-TTS-12Hz-1.7B-Base (`create_voice_clone_prompt`).

Ejecución por pasos con caché en disco (compatible con CPU y reanudable):
  --step probe
  --step design-finish      (completa vibrato_seed_303, elige ganadoras, genera quiebro)
  --step clone-sents --voice {garganta,vibrato} --start 0 --end 5
  --step assemble    --voice {garganta,vibrato}
  --step sz          --voice {garganta,vibrato} --start 0 --end 12
"""

import argparse
import gc
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_deleite as bd

SCRATCH_OUT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d0fce4cf-1853-43ca-83b0-4c4d4971afdb/scratch/qwen_out"
)
MUESTRAS_NUEVA = ROOT / "muestras" / "nueva"

MODEL_VD = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
MODEL_BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

PROBE_TEXT = "Clara cerró la ventana del estudio y escuchó el silencio de su casa."
CALIB_TEXT = (
    "Clara cerró la ventana y contempló la plaza azul en silencio, "
    "mientras escuchaba el corazón de la ciudad."
)
QUIEBRO_TEXT = (
    "En el silencio dorado de la madrugada, su voz acarició cada palabra con calma."
)

PROMPTS = {
    "garganta": (
        "A 45-year-old man from Madrid, Spain, speaking crisp Castilian Spanish with "
        "clear interdental z and c pronunciation, no Latin American or Andalusian accent. "
        "Legendary radio narrator voice: deep resonant baritone, rich chest voice, "
        "velvety smooth like butter, confident, warm, and captivating. Brisk, fluid, "
        "controlled pacing; clean dry studio microphone speech with zero fillers, "
        "laughs, breaths, or interjections."
    ),
    "vibrato": (
        "A 35-year-old woman from Madrid, Spain, speaking clear peninsular Castilian "
        "Spanish with distinct interdental z and c pronunciation. Velvety, golden, "
        "resonant timbre with the warm woody color of a reed flute; elegant, "
        "charismatic, soft, and intimate. Smooth, continuous audiobook narration with "
        "natural varied melody and zero falsetto breaks, zero fillers, clean close microphone."
    ),
    "vibrato_quiebro": (
        "A 35-year-old woman from Madrid, Spain, speaking clear peninsular Castilian "
        "Spanish with distinct interdental z and c pronunciation. Velvety, golden, "
        "resonant timbre with the warm woody color of a reed flute; elegant, "
        "charismatic, soft, and intimate, with a very brief, delicate, ultra-fast "
        "vocal flip between chest voice and light falsetto on the longest stressed vowels."
    ),
}

SEEDS = [101, 202, 303]


def split_passage_sentences(passage: str) -> list[dict]:
    items = []
    paras = [p.strip() for p in passage.strip().split("\n\n") if p.strip()]
    for pi, p in enumerate(paras):
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
        for si, s in enumerate(sents):
            items.append({
                "text": s,
                "para_idx": pi,
                "is_para_end": si == len(sents) - 1,
                "is_last": (pi == len(paras) - 1) and (si == len(sents) - 1),
            })
    return items


def pause_after_sec(item: dict, idx: int) -> float:
    if item["is_last"]:
        return 0.0
    if item["is_para_end"]:
        return [0.84, 0.78, 0.90, 0.80][item["para_idx"] % 4]
    return 0.38 if idx % 2 == 0 else 0.46


def rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def load_qwen(model_id: str, dtype_str: str):
    from qwen_tts import Qwen3TTSModel

    dt = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32
    t0 = time.perf_counter()
    try:
        model = Qwen3TTSModel.from_pretrained(model_id, device_map="cpu", dtype=dt)
    except TypeError:
        model = Qwen3TTSModel.from_pretrained(model_id, device_map="cpu", torch_dtype=dt)
    return model, time.perf_counter() - t0


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def normalize_dry(wav: np.ndarray, target_rms_db: float = -19.5, peak_cap_db: float = -1.5) -> np.ndarray:
    w = wav.astype(np.float32).copy()
    w -= float(np.mean(w))
    rms = float(np.sqrt(np.mean(w ** 2)))
    if rms > 1e-6:
        gain = 10.0 ** ((target_rms_db - 20.0 * math.log10(rms)) / 20.0)
        w *= gain
    pk = float(np.max(np.abs(w)))
    cap = 10.0 ** (peak_cap_db / 20.0)
    if pk > cap:
        w *= cap / pk
    return w


def trim_silence_edges(wav: np.ndarray, sr: int, pad_ms: int = 55, thresh_db: float = -42.0) -> np.ndarray:
    pk = float(np.max(np.abs(wav)))
    if pk < 1e-6:
        return wav
    thr = pk * (10.0 ** (thresh_db / 20.0))
    idx = np.where(np.abs(wav) > thr)[0]
    if len(idx) == 0:
        return wav
    pad = int(sr * pad_ms / 1000.0)
    s0 = max(0, int(idx[0]) - pad)
    s1 = min(len(wav), int(idx[-1]) + pad)
    out = wav[s0:s1].copy()
    fade = min(int(sr * 0.015), len(out) // 4)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def asr_check(wav: np.ndarray, sr: int, wm, expected_text: str):
    tmp_wav = SCRATCH_OUT / "_tmp_asr.wav"
    sf.write(str(tmp_wav), wav, sr)
    p = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ar", "16000", "-ac", "1", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    pcm16 = np.frombuffer(p.stdout, dtype=np.float32)
    segs, _ = wm.transcribe(pcm16, language="es", beam_size=5)
    hyp = " ".join(s.text.strip() for s in segs)

    norm = lambda s: re.sub(r"[^a-záéíóúüñ0-9]+", " ", s.lower()).strip().split()
    hyp_norm = re.sub(r"\b10\b", "diez", hyp.lower())
    ref_w = norm(expected_text)
    hyp_w = norm(hyp_norm)
    sm = SequenceMatcher(None, ref_w, hyp_w)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            diffs.append([tag, " ".join(ref_w[i1:i2]), " ".join(hyp_w[j1:j2])])
    return hyp, diffs, len(ref_w)


def measure_metrics(
    wav: np.ndarray,
    sr: int,
    is_male: bool,
    synth_sec: float,
    wm,
    expected_text: str,
    sent_wavs: list[np.ndarray] | None = None,
    sent_texts: list[str] | None = None,
):
    import parselmouth

    pf, pc = (50.0, 260.0) if is_male else (65.0, 350.0)
    dur = len(wav) / sr
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=pf, pitch_ceiling=pc)
    f0 = pitch.selected_array["frequency"]
    v = f0 > 0
    fv = f0[v]
    f0_med = float(np.median(fv)) if len(fv) else 0.0
    f0_p05 = float(np.percentile(fv, 5)) if len(fv) else 0.0
    f0_min = float(fv.min()) if len(fv) else 0.0
    mel_st = float(np.std(12.0 * np.log2(fv / f0_med))) if len(fv) and f0_med > 0 else 0.0

    # Voiced-only Praat Harmonicity (cc) matching benchmark_voz_nueva_piper.py
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=pf)
    hv = harm.values[0]
    ml = min(len(hv), len(v))
    h_voiced = hv[:ml][v[:ml] & (hv[:ml] > -200.0)]
    hnr_cc = float(np.mean(h_voiced)) if len(h_voiced) else 0.0

    # Pauses matching benchmark_voz_nueva_piper.py (rms_speech, -38 dB, >= 0.12 s)
    sp_rms = bd.rms_speech(wav)
    win_p = int(0.010 * sr)
    fr = np.array([float(np.sqrt(np.mean(wav[i * win_p : (i + 1) * win_p] ** 2))) for i in range(len(wav) // win_p)])
    is_sil = fr < sp_rms * (10.0 ** (-38.0 / 20.0))
    ns = np.where(~is_sil)[0]
    pauses = []
    if len(ns):
        cur = 0
        for fl in is_sil[ns[0] : ns[-1] + 1]:
            if fl:
                cur += 1
            else:
                if cur * 0.010 >= 0.12:
                    pauses.append(cur * 0.010)
                cur = 0
    pm = float(np.mean(pauses)) if pauses else 0.0
    pcv = float(np.std(pauses) / pm) if pauses and pm > 0 else 0.0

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

    sent_stats = []
    sent_dbs = []
    if sent_wavs and sent_texts:
        for sw, txt in zip(sent_wavs, sent_texts):
            sent_dbs.append(20.0 * math.log10(max(bd.rms_speech(sw), 1e-9)))
            ss = parselmouth.Sound(sw.astype(np.float64), sampling_frequency=sr)
            sf0 = ss.to_pitch(time_step=0.01, pitch_floor=pf, pitch_ceiling=pc).selected_array["frequency"]
            sv = sf0[sf0 > 0]
            if len(sv):
                tail = sv[int(len(sv) * 0.70):] if len(sv) > 6 else sv
                sent_stats.append({
                    "text": txt[:52],
                    "med": round(float(np.median(sv)), 1),
                    "p05": round(float(np.percentile(sv, 5)), 1),
                    "min": round(float(sv.min()), 1),
                    "tail_min": round(float(tail.min()), 1),
                    "mel_st": round(float(np.std(12.0 * np.log2(sv / np.median(sv)))), 2),
                })

    hyp, diffs, words = asr_check(wav, sr, wm, expected_text)
    wpm = words / (dur / 60.0) if dur > 0 else 0.0

    return {
        "sr": int(sr),
        "dur": round(dur, 2),
        "synth_sec": round(synth_sec, 2),
        "rtf": round(synth_sec / max(dur, 1e-6), 2),
        "ppm": round(wpm, 1),
        "f0_med": round(f0_med, 1),
        "f0_p05": round(f0_p05, 1),
        "f0_min": round(f0_min, 1),
        "mel_st": round(mel_st, 2),
        "hnr_cc": round(hnr_cc, 2),
        "pause_mean": round(pm, 2),
        "pause_cv": round(pcv, 2),
        "ratio_2_5": round(r25, 2),
        "ratio_box": round(rbox, 2),
        "vol_sd": round(float(np.std(sent_dbs)) if len(sent_dbs) > 1 else 0.0, 2),
        "asr_hyp": hyp,
        "asr_diffs_count": len(diffs),
        "asr_diffs": diffs,
        "sent_stats": sent_stats,
    }


def export_mp3(wav: np.ndarray, sr: int, mp3_path: Path):
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = SCRATCH_OUT / (mp3_path.stem + ".wav")
    sf.write(str(tmp_wav), wav, sr)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
        check=True,
    )
    print(f"Exported {mp3_path} ({mp3_path.stat().st_size} bytes)", flush=True)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def step_design_finish(dtype_str: str, threads: int):
    from faster_whisper import WhisperModel

    torch.set_num_threads(threads)
    SCRATCH_OUT.mkdir(parents=True, exist_ok=True)
    MUESTRAS_NUEVA.mkdir(parents=True, exist_ok=True)
    wm = WhisperModel("small", device="cpu", compute_type="int8")

    # Generate vibrato_seed_303 if missing
    v303_wav = SCRATCH_OUT / "vibrato_seed_303.wav"
    vd_model = None
    if not v303_wav.exists():
        vd_model, load_s = load_qwen(MODEL_VD, dtype_str)
        print(f"Loaded VoiceDesign in {load_s:.1f}s", flush=True)
        set_seed(303)
        t0 = time.perf_counter()
        wavs, sr = vd_model.generate_voice_design(
            text=CALIB_TEXT, language="Spanish", instruct=PROMPTS["vibrato"]
        )
        dt = time.perf_counter() - t0
        wav = trim_silence_edges(normalize_dry(np.asarray(wavs[0], dtype=np.float32).reshape(-1)), sr)
        sf.write(str(v303_wav), wav, sr)
        print(f"Generated vibrato_seed_303 in {dt:.1f}s (dur={len(wav)/sr:.2f}s)", flush=True)

    # Re-evaluate all 6 cached design WAVs with voiced HNR
    seeds_path = MUESTRAS_NUEVA / "qwen_semillas.json"
    rep_path = SCRATCH_OUT / "qwen_full_report.json"
    seeds_info = {
        "model_design": MODEL_VD,
        "model_clone": MODEL_BASE,
        "license": "Apache 2.0",
        "dtype": dtype_str,
        "device": "cpu",
        "voices": {},
    }
    report = load_json(rep_path)
    report.setdefault("design_attempts", {})
    report.setdefault("voices", {})

    winners = {}
    for vname, is_male in [("garganta", True), ("vibrato", False)]:
        print(f"\n=== Evaluación 3 intentos (HNR sonoro): {vname.upper()} ===", flush=True)
        attempts = []
        for sd in SEEDS:
            wp = SCRATCH_OUT / f"{vname}_seed_{sd}.wav"
            w, sr = sf.read(str(wp))
            m = measure_metrics(w.astype(np.float32), sr, is_male, 0.0, wm, CALIB_TEXT)
            m["seed"] = sd
            m["wav"] = str(wp)
            print(
                f"  seed={sd} | dur={m['dur']}s | F0={m['f0_med']}Hz (p05={m['f0_p05']}, min={m['f0_min']}) | "
                f"Mel={m['mel_st']}st | HNR_v={m['hnr_cc']}dB | ASR_err={m['asr_diffs_count']}",
                flush=True,
            )
            attempts.append(m)

        def score_cand(c):
            if is_male:
                f0_ok = 85 <= c["f0_med"] <= 130
                dur_ok = 5.0 <= c["dur"] <= 10.0
                return (f0_ok, dur_ok, -c["asr_diffs_count"], c["hnr_cc"])
            else:
                f0_ok = (175 <= c["f0_med"] <= 245) and (c["f0_min"] >= 120.0)
                dur_ok = 5.0 <= c["dur"] <= 10.0
                return (f0_ok, dur_ok, -c["asr_diffs_count"], c["hnr_cc"])

        best = max(attempts, key=score_cand)
        winners[vname] = best
        report["design_attempts"][vname] = [
            {k: a[k] for k in ["seed", "dur", "f0_med", "f0_p05", "f0_min", "mel_st", "hnr_cc", "asr_diffs_count", "asr_diffs"]}
            for a in attempts
        ]
        seeds_info["voices"][vname] = {
            "prompt": PROMPTS[vname],
            "seed_elegida": best["seed"],
            "calib_text": CALIB_TEXT,
            "intentos": [
                {"seed": a["seed"], "dur_sec": a["dur"], "f0_med": a["f0_med"], "f0_min": a["f0_min"], "hnr_voiced_db": a["hnr_cc"], "mel_st": a["mel_st"], "asr_diffs_count": a["asr_diffs_count"]}
                for a in attempts
            ],
        }
        print(f"  -> GANADORA {vname.upper()}: seed={best['seed']} (F0={best['f0_med']}Hz, min={best['f0_min']}Hz, HNR_v={best['hnr_cc']}dB)", flush=True)

    # Regenerate 1-sentence quiebro example once using winning vibrato seed (202)
    q_mp3 = MUESTRAS_NUEVA / "N4_vibrato_quiebro.mp3"
    q_prompt = (
        "A 35-year-old woman from Madrid, Spain, bright-warm golden voice around 210 Hz, "
        "clear peninsular Castilian Spanish with distinct interdental z and c pronunciation. "
        "Velvety, resonant timbre like a reed flute; elegant, charismatic, soft, and intimate, "
        "with a very brief, delicate, ultra-fast vocal flip between chest voice and light "
        "falsetto on the longest stressed vowels. Clean close microphone."
    )
    if vd_model is None:
        vd_model, load_s = load_qwen(MODEL_VD, dtype_str)
        print(f"Loaded VoiceDesign in {load_s:.1f}s", flush=True)
    set_seed(winners["vibrato"]["seed"])
    t0 = time.perf_counter()
    q_wavs, q_sr = vd_model.generate_voice_design(
        text=QUIEBRO_TEXT, language="Spanish", instruct=q_prompt
    )
    q_dt = time.perf_counter() - t0
    qw = trim_silence_edges(normalize_dry(np.asarray(q_wavs[0], dtype=np.float32).reshape(-1)), q_sr)
    qm = measure_metrics(qw, q_sr, False, q_dt, wm, QUIEBRO_TEXT)
    kept = bool(qm["f0_med"] >= 180.0 and qm["asr_diffs_count"] == 0)
    if kept:
        export_mp3(qw, q_sr, q_mp3)
    else:
        if q_mp3.exists():
            q_mp3.unlink()
        print(f"Quiebro descartado (F0={qm['f0_med']}Hz < 180 Hz o ASR_err={qm['asr_diffs_count']}): {q_mp3.name} eliminado", flush=True)
    seeds_info["voices"]["vibrato_quiebro"] = {
        "prompt": q_prompt,
        "seed": winners["vibrato"]["seed"],
        "text": QUIEBRO_TEXT,
        "dur_sec": qm["dur"],
        "gen_sec": round(q_dt, 2),
        "f0_med": qm["f0_med"],
        "f0_min": qm["f0_min"],
        "mel_st": qm["mel_st"],
        "hnr_voiced_db": qm["hnr_cc"],
        "asr_diffs_count": qm["asr_diffs_count"],
        "kept": kept,
    }
    report["vibrato_quiebro"] = {**qm, "kept": kept}
    save_json(seeds_path, seeds_info)
    save_json(rep_path, report)
    print(f"Quiebro: kept={kept} dur={qm['dur']}s gen={q_dt:.1f}s F0={qm['f0_med']}Hz min={qm['f0_min']}Hz mel={qm['mel_st']}st HNR_v={qm['hnr_cc']}dB ASR_err={qm['asr_diffs_count']}", flush=True)


def get_winner_ref(vname: str) -> tuple[str, int]:
    seeds = load_json(MUESTRAS_NUEVA / "qwen_semillas.json")
    sd = int(seeds["voices"][vname]["seed_elegida"])
    return str(SCRATCH_OUT / f"{vname}_seed_{sd}.wav"), sd


def step_clone_sents(voice: str, start: int, end: int, dtype_str: str, threads: int):
    torch.set_num_threads(threads)
    ref_wav, seed = get_winner_ref(voice)
    sents = split_passage_sentences(bd.PASSAGE)
    end = min(end, len(sents))

    model, load_s = load_qwen(MODEL_BASE, dtype_str)
    print(f"Loaded Base in {load_s:.1f}s | voice={voice} ref=seed_{seed} | sents [{start}:{end}]", flush=True)
    prompt_items = model.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=CALIB_TEXT)

    meta_path = SCRATCH_OUT / f"{voice}_sents_meta.json"
    meta = load_json(meta_path)
    for idx in range(start, end):
        out_wav = SCRATCH_OUT / f"{voice}_sent_{idx:02d}.wav"
        item = sents[idx]
        set_seed(seed)
        t0 = time.perf_counter()
        wavs, sr = model.generate_voice_clone(
            text=item["text"],
            language="Spanish",
            voice_clone_prompt=prompt_items,
            max_new_tokens=220,
        )
        dt = time.perf_counter() - t0
        pw = trim_silence_edges(normalize_dry(np.asarray(wavs[0], dtype=np.float32).reshape(-1)), sr, pad_ms=50)
        sf.write(str(out_wav), pw, sr)
        meta[str(idx)] = {"dur": round(len(pw) / sr, 3), "gen_sec": round(dt, 2), "sr": int(sr), "text": item["text"]}
        save_json(meta_path, meta)
        print(f"  [{idx+1:2d}/{len(sents)}] dur={len(pw)/sr:.2f}s gen={dt:.1f}s RTF={dt/max(len(pw)/sr,1e-3):.1f}x | {item['text'][:55]}", flush=True)


def step_assemble(voice: str):
    from faster_whisper import WhisperModel

    is_male = voice == "garganta"
    out_mp3 = MUESTRAS_NUEVA / ("N2_garganta_qwen.mp3" if is_male else "N4_vibrato_qwen.mp3")
    _, seed = get_winner_ref(voice)
    sents = split_passage_sentences(bd.PASSAGE)
    meta = load_json(SCRATCH_OUT / f"{voice}_sents_meta.json")

    parts, sent_wavs, sent_texts = [], [], []
    tot_synth = 0.0
    sr = 24000
    for idx, item in enumerate(sents):
        wp = SCRATCH_OUT / f"{voice}_sent_{idx:02d}.wav"
        pw, sr = sf.read(str(wp))
        pw = pw.astype(np.float32)
        parts.append(pw)
        sent_wavs.append(pw)
        sent_texts.append(item["text"])
        tot_synth += float(meta.get(str(idx), {}).get("gen_sec", 0.0))
        p_sec = pause_after_sec(item, idx)
        if p_sec > 0:
            parts.append(np.zeros(int(sr * p_sec), dtype=np.float32))

    full = np.concatenate(parts)
    export_mp3(full, sr, out_mp3)

    wm = WhisperModel("small", device="cpu", compute_type="int8")
    m = measure_metrics(full, sr, is_male, tot_synth, wm, bd.PASSAGE, sent_wavs, sent_texts)
    m["seed"] = seed
    m["license"] = "Apache 2.0 (Qwen3-TTS-12Hz-1.7B-VoiceDesign + Base)"

    rep_path = SCRATCH_OUT / "qwen_full_report.json"
    rep = load_json(rep_path)
    rep.setdefault("voices", {})
    existing_sz = rep["voices"].get(voice, {}).get("sz")
    if existing_sz:
        m["sz"] = existing_sz
    rep["voices"][voice] = m
    save_json(rep_path, rep)
    print(
        f">>> [{voice.upper()}] dur={m['dur']}s ppm={m['ppm']} | F0={m['f0_med']}Hz (p05={m['f0_p05']}, min={m['f0_min']}) | "
        f"Mel={m['mel_st']}st | HNR_v={m['hnr_cc']}dB | Pausa={m['pause_mean']}s CV={m['pause_cv']} | "
        f"2-5k={m['ratio_2_5']:+.2f} Box={m['ratio_box']:+.2f} | VolSD={m['vol_sd']} | "
        f"ASR_err={m['asr_diffs_count']} | gen={m['synth_sec']}s RTF={m['rtf']}x",
        flush=True,
    )
    if m["asr_diffs"]:
        print(f"    ASR diffs: {m['asr_diffs']}", flush=True)


def step_sz(voice: str, start: int, end: int, dtype_str: str, threads: int):
    torch.set_num_threads(threads)
    ref_wav, seed = get_winner_ref(voice)
    pairs = bd.MINIMAL_PAIRS
    end = min(end, len(pairs))
    sz_path = SCRATCH_OUT / f"{voice}_sz_cache.json"
    cache = load_json(sz_path)

    model, load_s = load_qwen(MODEL_BASE, dtype_str)
    print(f"Loaded Base in {load_s:.1f}s | s/z {voice} [{start}:{end}]", flush=True)
    prompt_items = model.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=CALIB_TEXT)

    sr = 24000
    upper = min(10000.0, sr * 0.48)
    win = int(0.025 * sr)
    hop = int(0.005 * sr)
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    band = (freqs >= 4000.0) & (freqs <= upper)

    def sib_db(w):
        es = [
            float(np.mean((np.abs(np.fft.rfft(w[i : i + win] * hann)) ** 2)[band]))
            for i in range(0, max(1, len(w) - win), hop)
        ]
        return 10.0 * math.log10(max(float(np.percentile(es, 98)), 1e-12)) if es else -100.0

    for idx in range(start, end):
        ws, wz = pairs[idx]
        key = f"{ws}/{wz}"
        set_seed(seed)
        ws_wavs, sr = model.generate_voice_clone(
            text=f"{ws}.", language="Spanish", voice_clone_prompt=prompt_items, max_new_tokens=72
        )
        set_seed(seed)
        wz_wavs, _ = model.generate_voice_clone(
            text=f"{wz}.", language="Spanish", voice_clone_prompt=prompt_items, max_new_tokens=72
        )
        rs = np.asarray(ws_wavs[0], dtype=np.float32).reshape(-1)
        rz = np.asarray(wz_wavs[0], dtype=np.float32).reshape(-1)
        d = sib_db(rs) - sib_db(rz)
        dur_s = round(len(rs) / sr, 3)
        dur_z = round(len(rz) / sr, 3)
        cache[key] = {"db": round(float(d), 2), "dur_s": dur_s, "dur_z": dur_z}
        save_json(sz_path, cache)
        print(f"  [{idx+1:2d}/12] {ws:8s}/{wz:8s}: {d:+6.2f} dB (dur_s={dur_s:.2f}s, dur_z={dur_z:.2f}s)", flush=True)

    if len(cache) == len(pairs):
        def _db(v):
            return v["db"] if isinstance(v, dict) else float(v)
        all_p = [[ws, wz, _db(cache[f"{ws}/{wz}"])] for ws, wz in pairs]
        deltas = [p[2] for p in all_p]
        short_words = [
            f"{ws}/{wz} ({cache[f'{ws}/{wz}']['dur_s']:.2f}/{cache[f'{ws}/{wz}']['dur_z']:.2f}s)"
            for ws, wz in pairs
            if isinstance(cache[f"{ws}/{wz}"], dict) and (cache[f"{ws}/{wz}"]["dur_s"] < 0.25 or cache[f"{ws}/{wz}"]["dur_z"] < 0.25)
        ]
        sz_obj = {
            "passed": sum(1 for d in deltas if d >= 4.0),
            "min_db": round(float(min(deltas)), 2),
            "mean_db": round(float(np.mean(deltas)), 2),
            "band": f"4000-{int(upper)}Hz",
            "short_words_lt_025s": short_words,
            "pairs": all_p,
        }
        rep_path = SCRATCH_OUT / "qwen_full_report.json"
        rep = load_json(rep_path)
        rep.setdefault("voices", {}).setdefault(voice, {})["sz"] = sz_obj
        save_json(rep_path, rep)
        print(f">>> [{voice.upper()}] s/z = {sz_obj['passed']}/12 (min={sz_obj['min_db']:+.2f} dB, mean={sz_obj['mean_db']:+.2f} dB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["design-finish", "clone-sents", "assemble", "sz"])
    ap.add_argument("--voice", choices=["garganta", "vibrato"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=12)
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    if args.step == "design-finish":
        step_design_finish(args.dtype, args.threads)
    elif args.step == "clone-sents":
        step_clone_sents(args.voice, args.start, args.end, args.dtype, args.threads)
    elif args.step == "assemble":
        step_assemble(args.voice)
    elif args.step == "sz":
        step_sz(args.voice, args.start, args.end, args.dtype, args.threads)


if __name__ == "__main__":
    main()
