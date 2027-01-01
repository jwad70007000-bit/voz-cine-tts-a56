#!/usr/bin/env python3
"""FASE 2: Búsqueda de voz MAESTRA castellana desde cero con VoxCPM2 Voice Design
(`Z3NN001/VoxCPM2-Castilian-Spanish`, Apache 2.0, LoRA PyTorch sobre `openbmb/VoxCPM2`,
Apache 2.0; datos: CML-TTS CC BY 4.0 + VoxPopuli © Parlamento Europeo).

NO usa N5, N6, N1, N2, N4, D_pocket, Sharvard ni Valeria como referencias.
Salida nativa a 48 kHz EN CRUDO: sin EQ, sin cambio de tono, sin compresor y sin estirar
(solo recorte de clics/silencio en extremos + ganancia escalar a -19 dBFS).

Pasos reanudables:
  --step probe
  --step screen --voice {m1,m2,m3} [--start 0 --end 4] [--steps 10] [--no-lora]
  --step fallback-clone --voice {m1,m2,m3} [--steps 10]
  --step lucia --voice {m1,m2,m3} [--steps 10]
  --step sz --voice {m1,m2,m3} [--n-pairs 12] [--steps 10]
  --step report
"""

import argparse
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

# PyTorch 2.16 removed torch.jit.script; VoxCPM2 uses it only as a decorator in audio_vae.py
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *a, **kw: fn

ROOT = Path(__file__).resolve().parent.parent
SC = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d0fce4cf-1853-43ca-83b0-4c4d4971afdb/scratch"
)
OUT = SC / "fase2_out"
MUESTRAS_MAESTRA = ROOT / "muestras" / "maestra"

BASE_MODEL_ID = "openbmb/VoxCPM2"
LORA_REPO_ID = "Z3NN001/VoxCPM2-Castilian-Spanish"

CALIB_TEXT = "Lucía cerró la puerta azul de la plaza y dejó una taza sobre la mesa sin prisa."
CALIB_THETA_WORDS = {"lucía", "cerró", "azul", "plaza", "taza"}
CALIB_S_WORDS = {"sobre", "mesa", "sin", "prisa"}

LUCIA_FULL_TEXT = (
    "La primera vez que Lucía entró en aquella casa, pensó que alguien la estaba esperando. "
    "No había nadie. Solo un reloj parado, una taza con café todavía caliente y una ventana "
    "abierta al mar. ¿Quién deja el café a medias y se marcha sin cerrar la puerta? "
    "Dio dos pasos, contuvo la respiración y entonces lo oyó: una risa suave, casi de niño, "
    "al final del pasillo. ¡Qué tontería!, se dijo. Las casas vacías no se ríen. "
    "Pero encendió la luz, por si acaso. A veces la valentía consiste en eso: en tener miedo, "
    "hacer la gracia y seguir caminando."
)

LUCIA_SEGMENTS = [
    ("La primera vez que Lucía entró en aquella casa, pensó que alguien la estaba esperando.", 0.55),
    ("No había nadie.", 0.50),
    ("Solo un reloj parado, una taza con café todavía caliente y una ventana abierta al mar.", 0.55),
    ("¿Quién deja el café a medias y se marcha sin cerrar la puerta?", 0.62),
    ("Dio dos pasos, contuvo la respiración y entonces lo oyó: una risa suave, casi de niño, al final del pasillo.", 0.55),
    ("¡Qué tontería!, se dijo. Las casas vacías no se ríen.", 0.48),
    ("Pero encendió la luz, por si acaso.", 0.52),
    ("A veces la valentía consiste en eso: en tener miedo, hacer la gracia y seguir caminando.", 0.0),
]

LUCIA_THETA_WORDS = {"vez", "lucía", "taza", "cerrar", "luz", "veces", "hacer", "gracia", "vacías", "encendió"}
LUCIA_S_WORDS = {"casa", "pensó", "solo", "pasos", "risa", "suave", "pasillo", "casas", "acaso", "seguir"}

ALL_PAIRS = [
    ("casa", "caza"),
    ("coser", "cocer"),
    ("sima", "cima"),
    ("tasa", "taza"),
    ("siervo", "ciervo"),
    ("poso", "pozo"),
    ("asar", "azar"),
    ("sumo", "zumo"),
    ("seda", "ceda"),
    ("seno", "ceno"),
    ("siento", "ciento"),
    ("abrasar", "abrazar"),
]

VOICES = {
    "m1": {
        "mp3": "M1_mujer_narradora.mp3",
        "label": "MUJER 1 (narradora, ~40 años, Madrid)",
        "is_male": False,
        "f0_range": (155.0, 265.0),
        "desc": (
            "(A 40-year-old woman from Madrid, Spain, Castilian Spanish accent with clear "
            "interdental z and c, professional audiobook narrator, warm, intimate, calm "
            "authority, expressive and intentional)"
        ),
    },
    "m2": {
        "mp3": "M2_mujer_cercana.mp3",
        "label": "MUJER 2 (cercana, ~32 años, castellana)",
        "is_male": False,
        "f0_range": (165.0, 285.0),
        "desc": (
            "(A 32-year-old Castilian woman from Spain, clear Spanish accent with interdental "
            "z and c, bright, agile, natural and warm, speaking like telling a story to a "
            "close friend)"
        ),
    },
    "m3": {
        "mp3": "M3_hombre_radio.mp3",
        "label": "HOMBRE (radio, ~45 años, Madrid)",
        "is_male": True,
        "f0_range": (80.0, 155.0),
        "desc": (
            "(A 45-year-old man from Madrid, Spain, Castilian Spanish accent with clear "
            "interdental z and c, deep resonant warm voice, rhythmic radio narrator)"
        ),
    },
}

SEEDS_8 = [11, 22, 33, 44, 55, 66, 77, 88]
FALLBACK_SEEDS = [11, 22, 33]


def rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_json(p: Path, d: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def raw_hygiene(wav: np.ndarray, sr: int, target_dbfs: float = -19.0, peak_cap_dbfs: float = -1.0) -> np.ndarray:
    """SOLO higiene en crudo: quitar clic/silencio aislado en extremos + ganancia escalar.
    Sin EQ, sin cambio de tono, sin compresor, sin estirar."""
    w = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    w -= float(np.mean(w))
    # Detect active region skipping tiny isolated clicks (< 15 ms) at start/end
    win = max(1, int(0.010 * sr))
    n_f = len(w) // win
    if n_f >= 6:
        rms_f = np.array([float(np.sqrt(np.mean(w[i * win : (i + 1) * win] ** 2))) for i in range(n_f)])
        thr = max(float(np.max(rms_f)) * (10.0 ** (-38.0 / 20.0)), 1e-4)
        active = rms_f > thr
        # Remove isolated 1-frame clicks separated by >= 3 silent frames
        for i in range(n_f):
            if active[i]:
                left = active[max(0, i - 3) : i].any()
                right = active[i + 1 : min(n_f, i + 4)].any()
                if not left and not right:
                    active[i] = False
        idx = np.where(active)[0]
        if len(idx) > 0:
            pad = int(0.045 * sr)
            s0 = max(0, int(idx[0]) * win - pad)
            s1 = min(len(w), (int(idx[-1]) + 1) * win + pad)
            w = w[s0:s1].copy()

    # Tiny 12 ms edge fade only to avoid clicks at cut points
    fade = min(int(0.012 * sr), len(w) // 6)
    if fade > 0:
        w[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        w[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    # Scalar RMS gain (active speech frames only) — NO compression!
    a_abs = np.abs(w)
    act = w[a_abs > (float(np.max(a_abs)) * 0.05)] if np.any(a_abs > 1e-5) else w
    sp_rms = float(np.sqrt(np.mean(act ** 2))) if len(act) else 0.0
    if sp_rms > 1e-6:
        gain = (10.0 ** (target_dbfs / 20.0)) / sp_rms
        w *= gain
    cap = 10.0 ** (peak_cap_dbfs / 20.0)
    pk = float(np.max(np.abs(w)))
    if pk > cap:
        w *= cap / pk
    return w


def decode_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    tmp = OUT / "_tmp_asr.wav"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(tmp), wav.astype(np.float32), sr)
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(tmp), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(p.stdout, dtype=np.float32)


def norm_words(t: str) -> list[str]:
    return re.findall(r"[a-záéíóúüñ0-9]+", t.lower())


def asr_check(wm, wav: np.ndarray, sr: int, expected: str, word_timestamps: bool = False):
    a16 = decode_16k(wav, sr)
    segs, _ = wm.transcribe(a16, language="es", beam_size=5, vad_filter=False, word_timestamps=word_timestamps)
    segs_l = list(segs)
    hyp = " ".join(s.text.strip() for s in segs_l)
    ref_w = norm_words(expected)
    hyp_w = norm_words(hyp)
    sm = SequenceMatcher(None, ref_w, hyp_w)
    diffs = [
        [t, " ".join(ref_w[i1:i2]), " ".join(hyp_w[j1:j2])]
        for t, i1, i2, j1, j2 in sm.get_opcodes()
        if t != "equal"
    ]
    wts = []
    if word_timestamps:
        for s in segs_l:
            for wd in (s.words or []):
                wts.append({"word": wd.word.strip(), "start": float(wd.start), "end": float(wd.end)})
    return hyp, diffs, len(ref_w), wts


def sibilant_db_4_10k(wav: np.ndarray, sr: int) -> float:
    upper = min(10000.0, sr * 0.48)
    win = int(0.025 * sr)
    hop = int(0.005 * sr)
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    band = (freqs >= 4000.0) & (freqs <= upper)
    if len(wav) < win:
        return -100.0
    es = [
        float(np.mean((np.abs(np.fft.rfft(wav[i : i + win] * hann)) ** 2)[band]))
        for i in range(0, max(1, len(wav) - win), hop)
    ]
    return 10.0 * math.log10(max(float(np.percentile(es, 98)), 1e-12)) if es else -100.0


def measure_internal_sz(wav: np.ndarray, sr: int, wts: list[dict], s_words: set[str], theta_words: set[str]) -> dict:
    """Compara energía pico 4–10 kHz en palabras con /s/ puro vs palabras con /θ/ puro (z/ce/ci)."""
    s_dbs, th_dbs = [], []
    s_list, th_list = [], []
    for wd in wts:
        tok = re.sub(r"[^a-záéíóúüñ]", "", wd["word"].lower())
        i0 = max(0, int((wd["start"] - 0.03) * sr))
        i1 = min(len(wav), int((wd["end"] + 0.03) * sr))
        if i1 - i0 < int(0.05 * sr):
            continue
        db = sibilant_db_4_10k(wav[i0:i1], sr)
        if tok in s_words:
            s_dbs.append(db)
            s_list.append((tok, round(db, 1)))
        elif tok in theta_words:
            th_dbs.append(db)
            th_list.append((tok, round(db, 1)))
    if not s_dbs or not th_dbs:
        return {"delta_db": 0.0, "s_median_db": None, "theta_median_db": None, "s_count": len(s_dbs), "theta_count": len(th_dbs)}
    s_med = float(np.median(s_dbs))
    th_med = float(np.median(th_dbs))
    return {
        "delta_db": round(s_med - th_med, 2),
        "s_median_db": round(s_med, 2),
        "theta_median_db": round(th_med, 2),
        "s_words": s_list,
        "theta_words": th_list,
    }


def measure_acoustics(wav: np.ndarray, sr: int, is_male: bool) -> dict:
    import parselmouth

    dur = len(wav) / sr
    pf, pc = (50.0, 260.0) if is_male else (65.0, 350.0)
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    f0 = snd.to_pitch(time_step=0.01, pitch_floor=pf, pitch_ceiling=pc).selected_array["frequency"]
    v = f0 > 0
    fv = f0[v]
    f0_med = float(np.median(fv)) if len(fv) else 0.0
    f0_p05 = float(np.percentile(fv, 5)) if len(fv) else 0.0
    f0_min = float(fv.min()) if len(fv) else 0.0
    mel_st = float(np.std(12.0 * np.log2(fv / f0_med))) if len(fv) and f0_med > 0 else 0.0
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=pf)
    hv = harm.values[0]
    ml = min(len(hv), len(v))
    h_v = hv[:ml][v[:ml] & (hv[:ml] > -200.0)]
    hnr_cc = float(np.mean(h_v)) if len(h_v) else 0.0
    return {
        "sr": int(sr),
        "dur": round(dur, 2),
        "f0_med": round(f0_med, 1),
        "f0_p05": round(f0_p05, 1),
        "f0_min": round(f0_min, 1),
        "mel_st": round(mel_st, 2),
        "hnr_cc": round(hnr_cc, 2),
    }


def load_voxcpm(use_lora: bool = True, threads: int = 4):
    from huggingface_hub import snapshot_download
    from voxcpm import VoxCPM
    from voxcpm.model.voxcpm import LoRAConfig

    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    if use_lora:
        lora_repo = snapshot_download(LORA_REPO_ID, allow_patterns=["lora/*"], local_files_only=True)
        lora_dir = str(Path(lora_repo) / "lora")
        lc_raw = json.loads((Path(lora_dir) / "lora_config.json").read_text(encoding="utf-8"))["lora_config"]
        lc = LoRAConfig(**lc_raw)
        model = VoxCPM.from_pretrained(
            BASE_MODEL_ID,
            load_denoiser=False,
            optimize=False,
            device="cpu",
            local_files_only=True,
            lora_config=lc,
            lora_weights_path=lora_dir,
        )
    else:
        model = VoxCPM.from_pretrained(
            BASE_MODEL_ID,
            load_denoiser=False,
            optimize=False,
            device="cpu",
            local_files_only=True,
        )
    dt = time.perf_counter() - t0
    sr = int(model.tts_model.sample_rate)
    return model, sr, dt


def gen_once(model, text: str, seed: int, steps: int = 10, cfg_value: float = 2.0, ref_wav: str | None = None):
    set_seed(seed)
    kwargs = dict(
        text=text,
        cfg_value=cfg_value,
        inference_timesteps=steps,
        normalize=False,
        denoise=False,
        retry_badcase=False,
    )
    if ref_wav is not None:
        kwargs["reference_wav_path"] = ref_wav
    t0 = time.perf_counter()
    wav = model.generate(**kwargs)
    dt = time.perf_counter() - t0
    return np.asarray(wav, dtype=np.float32).reshape(-1), dt


def step_probe(steps: int, threads: int):
    from faster_whisper import WhisperModel

    OUT.mkdir(parents=True, exist_ok=True)
    rss0 = rss_gb()
    print(f"=== PROBE VoxCPM2-Castilian-Spanish (CPU, steps={steps}, threads={threads}) ===", flush=True)
    print(f"RSS before load: {rss0:.2f} GB", flush=True)
    model, sr, load_s = load_voxcpm(use_lora=True, threads=threads)
    rss1 = rss_gb()
    print(f"Loaded in {load_s:.1f}s | sr={sr} Hz | RSS={rss1:.2f} GB | Peak={peak_rss_gb():.2f} GB", flush=True)

    prompt = VOICES["m1"]["desc"] + CALIB_TEXT
    wav, gen_s = gen_once(model, prompt, seed=11, steps=steps, cfg_value=2.0)
    wav = raw_hygiene(wav, sr)
    dur = len(wav) / sr
    rtf = gen_s / max(dur, 1e-3)
    out_w = OUT / "probe_voxcpm.wav"
    sf.write(str(out_w), wav, sr)

    wm = WhisperModel("small", device="cpu", compute_type="int8")
    ac = measure_acoustics(wav, sr, False)
    hyp, diffs, nw, wts = asr_check(wm, wav, sr, CALIB_TEXT, word_timestamps=True)
    sz_int = measure_internal_sz(wav, sr, wts, CALIB_S_WORDS, CALIB_THETA_WORDS)

    rep = {
        "model": LORA_REPO_ID,
        "base_model": BASE_MODEL_ID,
        "device": "cpu",
        "threads": threads,
        "inference_timesteps": steps,
        "load_sec": round(load_s, 2),
        "rss_before_gb": round(rss0, 2),
        "rss_after_load_gb": round(rss1, 2),
        "peak_rss_gb": round(peak_rss_gb(), 2),
        "sr": sr,
        "dur_sec": round(dur, 2),
        "gen_sec": round(gen_s, 2),
        "rtf": round(rtf, 2),
        "acoustics": ac,
        "asr_hyp": hyp,
        "asr_diffs_count": len(diffs),
        "asr_diffs": diffs,
        "sz_internal": sz_int,
    }
    save_json(OUT / "probe_voxcpm.json", rep)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


def score_candidate(c: dict, is_male: bool, f0_lo: float, f0_hi: float):
    f0_ok = f0_lo <= c["ac"]["f0_med"] <= f0_hi
    dur_ok = 3.6 <= c["ac"]["dur"] <= 9.5
    asr_ok = c["asr_diffs_count"] <= 2
    sz_ok = c["sz_internal"]["delta_db"] >= 4.0
    # Prioritize non-seseo + naturalness & intonation variety (NOT ASR alone!)
    mel = c["ac"]["mel_st"]
    # Sweet spot around 2.8–4.8 st; reward lively expression gently
    express = min(mel, 4.8) - 0.8 * max(0.0, mel - 5.2)
    nat = express + 0.12 * min(c["ac"]["hnr_cc"], 20.0) - 0.45 * c["asr_diffs_count"]
    return (sz_ok, f0_ok and dur_ok and asr_ok, nat if sz_ok else c["sz_internal"]["delta_db"])


def step_screen(voice: str, start: int, end: int, steps: int, threads: int, use_lora: bool):
    from faster_whisper import WhisperModel

    vcfg = VOICES[voice]
    tag = "lora" if use_lora else "base"
    seeds = SEEDS_8[start:end] if use_lora else FALLBACK_SEEDS[start:end]
    vdir = OUT / f"{voice}_screen_{tag}"
    vdir.mkdir(parents=True, exist_ok=True)
    meta_p = vdir / "meta.json"
    meta = load_json(meta_p)

    model, sr, load_s = load_voxcpm(use_lora=use_lora, threads=threads)
    wm = WhisperModel("small", device="cpu", compute_type="int8")
    print(f"\n=== SCREEN {voice.upper()} ({tag}) seeds={seeds} steps={steps} (loaded {load_s:.1f}s) ===", flush=True)

    prompt = vcfg["desc"] + CALIB_TEXT
    for sd in seeds:
        wav, gen_s = gen_once(model, prompt, seed=sd, steps=steps, cfg_value=2.0)
        wav = raw_hygiene(wav, sr)
        wp = vdir / f"seed_{sd}.wav"
        sf.write(str(wp), wav, sr)
        ac = measure_acoustics(wav, sr, vcfg["is_male"])
        hyp, diffs, _, wts = asr_check(wm, wav, sr, CALIB_TEXT, word_timestamps=True)
        sz_int = measure_internal_sz(wav, sr, wts, CALIB_S_WORDS, CALIB_THETA_WORDS)
        entry = {
            "seed": sd,
            "wav": str(wp),
            "gen_sec": round(gen_s, 2),
            "rtf": round(gen_s / max(ac["dur"], 1e-3), 2),
            "ac": ac,
            "asr_hyp": hyp,
            "asr_diffs_count": len(diffs),
            "asr_diffs": diffs,
            "sz_internal": sz_int,
            "source_mode": tag,
        }
        meta[str(sd)] = entry
        save_json(meta_p, meta)
        print(
            f"  seed={sd:2d} | dur={ac['dur']:4.2f}s gen={gen_s:5.1f}s RTF={entry['rtf']:4.1f}x | "
            f"F0={ac['f0_med']:5.1f}Hz(min={ac['f0_min']:4.1f}) Mel={ac['mel_st']:4.2f}st HNR={ac['hnr_cc']:5.2f}dB | "
            f"s/z_int={sz_int['delta_db']:+5.2f}dB | ASR={len(diffs)} {diffs}",
            flush=True,
        )

    # Show current winner across all cached seeds
    all_c = list(meta.values())
    if all_c:
        lo, hi = vcfg["f0_range"]
        best = max(all_c, key=lambda c: score_candidate(c, vcfg["is_male"], lo, hi))
        print(
            f"  -> Best so far ({len(all_c)} seeds): seed={best['seed']} | s/z_int={best['sz_internal']['delta_db']:+.2f}dB | "
            f"F0={best['ac']['f0_med']}Hz Mel={best['ac']['mel_st']}st HNR={best['ac']['hnr_cc']}dB ASR={best['asr_diffs_count']}",
            flush=True,
        )


def step_fallback_clone(voice: str, steps: int, threads: int):
    """Solo si las 8 semillas Voice Design del LoRA castellano sesean:
    toma la mejor semilla del VoxCPM2 original y la clona en el modelo castellano."""
    from faster_whisper import WhisperModel

    vcfg = VOICES[voice]
    base_meta = load_json(OUT / f"{voice}_screen_base" / "meta.json")
    if not base_meta:
        raise RuntimeError(f"Primero ejecuta --step screen --voice {voice} --no-lora")
    lo, hi = vcfg["f0_range"]
    best_base = max(
        base_meta.values(),
        key=lambda c: (lo <= c["ac"]["f0_med"] <= hi, c["asr_diffs_count"] <= 2, min(c["ac"]["mel_st"], 4.8) + 0.12 * min(c["ac"]["hnr_cc"], 20.0)),
    )
    print(f"Base VoxCPM2 ref chosen: seed={best_base['seed']} ({best_base['wav']})", flush=True)

    fdir = OUT / f"{voice}_screen_fallback"
    fdir.mkdir(parents=True, exist_ok=True)
    meta_p = fdir / "meta.json"
    meta = {}
    model, sr, _ = load_voxcpm(use_lora=True, threads=threads)
    wm = WhisperModel("small", device="cpu", compute_type="int8")

    for sd in FALLBACK_SEEDS:
        wav, gen_s = gen_once(model, CALIB_TEXT, seed=sd, steps=steps, cfg_value=2.0, ref_wav=best_base["wav"])
        wav = raw_hygiene(wav, sr)
        wp = fdir / f"seed_{sd}.wav"
        sf.write(str(wp), wav, sr)
        ac = measure_acoustics(wav, sr, vcfg["is_male"])
        hyp, diffs, _, wts = asr_check(wm, wav, sr, CALIB_TEXT, word_timestamps=True)
        sz_int = measure_internal_sz(wav, sr, wts, CALIB_S_WORDS, CALIB_THETA_WORDS)
        meta[str(sd)] = {
            "seed": sd,
            "wav": str(wp),
            "base_seed_ref": best_base["seed"],
            "gen_sec": round(gen_s, 2),
            "rtf": round(gen_s / max(ac["dur"], 1e-3), 2),
            "ac": ac,
            "asr_hyp": hyp,
            "asr_diffs_count": len(diffs),
            "asr_diffs": diffs,
            "sz_internal": sz_int,
            "source_mode": "base_then_lora",
        }
        save_json(meta_p, meta)
        print(
            f"  [fallback] seed={sd} | F0={ac['f0_med']}Hz Mel={ac['mel_st']}st HNR={ac['hnr_cc']}dB | "
            f"s/z_int={sz_int['delta_db']:+.2f}dB | ASR={len(diffs)}",
            flush=True,
        )


def pick_winning_ref(voice: str) -> dict:
    vcfg = VOICES[voice]
    lo, hi = vcfg["f0_range"]
    candidates = []
    for sub in [f"{voice}_screen_lora", f"{voice}_screen_fallback"]:
        m = load_json(OUT / sub / "meta.json")
        candidates.extend(m.values())
    if not candidates:
        raise RuntimeError(f"Sin candidatos para {voice}")
    return max(candidates, key=lambda c: score_candidate(c, vcfg["is_male"], lo, hi))


def step_lucia(voice: str, steps: int, threads: int, start: int = 0, end: int = 8):
    from faster_whisper import WhisperModel

    vcfg = VOICES[voice]
    win = pick_winning_ref(voice)
    ldir = OUT / f"{voice}_lucia"
    ldir.mkdir(parents=True, exist_ok=True)
    end = min(end, len(LUCIA_SEGMENTS))
    seg_meta_p = ldir / "segs_meta.json"
    seg_meta = load_json(seg_meta_p)

    # Generate requested slice if any segment in [start:end] is requested
    if start < end:
        print(
            f"\n=== LUCÍA · {voice.upper()} [{start}:{end}]/{len(LUCIA_SEGMENTS)} (ref=seed_{win['seed']}, "
            f"s/z_int={win['sz_internal']['delta_db']:+.2f}dB, mode={win['source_mode']}, steps={steps}) ===",
            flush=True,
        )
        model, sr, load_s = load_voxcpm(use_lora=True, threads=threads)
        print(f"Loaded in {load_s:.1f}s (sr={sr} Hz)", flush=True)
        for idx in range(start, end):
            txt, _ = LUCIA_SEGMENTS[idx]
            sw_p = ldir / f"seg_{idx:02d}.wav"
            wav, gen_s = gen_once(model, txt, seed=int(win["seed"]), steps=steps, cfg_value=2.0, ref_wav=win["wav"])
            wav = raw_hygiene(wav, sr)
            sf.write(str(sw_p), wav, sr)
            ac = measure_acoustics(wav, sr, vcfg["is_male"])
            seg_meta[str(idx)] = {"text": txt[:55], "gen_sec": round(gen_s, 1), **ac}
            save_json(seg_meta_p, seg_meta)
            print(
                f"  [{idx+1}/{len(LUCIA_SEGMENTS)}] dur={ac['dur']:4.2f}s gen={gen_s:5.1f}s | "
                f"F0={ac['f0_med']:5.1f}Hz(min={ac['f0_min']:4.1f}) Mel={ac['mel_st']:4.2f}st HNR={ac['hnr_cc']:4.1f}dB | {txt[:48]}",
                flush=True,
            )

    # Only assemble when all 8 segments are present
    all_exist = all((ldir / f"seg_{i:02d}.wav").exists() for i in range(len(LUCIA_SEGMENTS)))
    if not all_exist:
        print(f"  (Slice [{start}:{end}] saved; waiting for remaining segments before assembling.)", flush=True)
        return

    parts, sent_wavs, sent_stats = [], [], []
    tot_gen = 0.0
    sr = 48000
    for idx, (txt, p_sec) in enumerate(LUCIA_SEGMENTS):
        wav, sr = sf.read(str(ldir / f"seg_{idx:02d}.wav"))
        wav = wav.astype(np.float32)
        sm = seg_meta.get(str(idx), {"text": txt[:55], "gen_sec": 0.0, **measure_acoustics(wav, sr, vcfg["is_male"])})
        tot_gen += float(sm.get("gen_sec", 0.0))
        sent_stats.append(sm)
        sent_wavs.append(wav)
        parts.append(wav)
        if p_sec > 0:
            parts.append(np.zeros(int(sr * p_sec), dtype=np.float32))

    full = np.concatenate(parts)
    full_wav_p = ldir / "lucia_full_48k.wav"
    sf.write(str(full_wav_p), full, sr)

    wm = WhisperModel("small", device="cpu", compute_type="int8")
    hyp, diffs, nw, wts = asr_check(wm, full, sr, LUCIA_FULL_TEXT, word_timestamps=True)
    ac_full = measure_acoustics(full, sr, vcfg["is_male"])
    sz_lucia = measure_internal_sz(full, sr, wts, LUCIA_S_WORDS, LUCIA_THETA_WORDS)
    ppm = round(nw / (ac_full["dur"] / 60.0), 1) if ac_full["dur"] > 0 else 0.0
    sent_dbs = [20.0 * math.log10(max(float(np.sqrt(np.mean(sw ** 2))), 1e-9)) for sw in sent_wavs]

    mp3_out = MUESTRAS_MAESTRA / vcfg["mp3"]
    MUESTRAS_MAESTRA.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(full_wav_p), "-ar", "48000", "-codec:a", "libmp3lame", "-b:a", "256k", str(mp3_out)],
        check=True,
    )
    res = {
        "voice": voice,
        "label": vcfg["label"],
        "mp3": vcfg["mp3"],
        "mp3_bytes": mp3_out.stat().st_size,
        "ref_used": win,
        "sr": sr,
        "dur_s": ac_full["dur"],
        "gen_sec": round(tot_gen, 2),
        "rtf": round(tot_gen / max(ac_full["dur"], 1e-3), 2),
        "ppm": ppm,
        "ac": ac_full,
        "vol_sd": round(float(np.std(sent_dbs)), 2),
        "asr_hyp": hyp,
        "asr_diffs_count": len(diffs),
        "asr_diffs": diffs,
        "sz_lucia_internal": sz_lucia,
        "sent_stats": sent_stats,
    }
    save_json(ldir / "lucia_report.json", res)
    print(
        f">>> [{voice.upper()} LUCÍA] 48kHz | dur={ac_full['dur']}s ppm={ppm} | F0={ac_full['f0_med']}Hz(p05={ac_full['f0_p05']}, min={ac_full['f0_min']}) | "
        f"Mel={ac_full['mel_st']}st HNR={ac_full['hnr_cc']}dB | s/z_lucia={sz_lucia['delta_db']:+.2f}dB | "
        f"ASR_err={len(diffs)} {diffs} | RTF={res['rtf']}x -> {mp3_out} ({mp3_out.stat().st_size} bytes)",
        flush=True,
    )


def step_sz(voice: str, n_pairs: int, steps: int, threads: int):
    vcfg = VOICES[voice]
    win = pick_winning_ref(voice)
    pairs = ALL_PAIRS[:n_pairs]
    sdir = OUT / f"{voice}_sz"
    sdir.mkdir(parents=True, exist_ok=True)
    model, sr, _ = load_voxcpm(use_lora=True, threads=threads)

    print(f"\n=== PARES MÍNIMOS s/z · {voice.upper()} ({n_pairs} pares, ref=seed_{win['seed']}) ===", flush=True)
    rows = []
    passed = 0
    for idx, (ws, wz) in enumerate(pairs):
        ys, _ = gen_once(model, f"Digo {ws}.", seed=int(win["seed"]), steps=steps, cfg_value=2.0, ref_wav=win["wav"])
        yz, _ = gen_once(model, f"Digo {wz}.", seed=int(win["seed"]), steps=steps, cfg_value=2.0, ref_wav=win["wav"])
        ys = raw_hygiene(ys, sr)
        yz = raw_hygiene(yz, sr)
        d = sibilant_db_4_10k(ys, sr) - sibilant_db_4_10k(yz, sr)
        if d >= 4.0:
            passed += 1
        rows.append([ws, wz, round(float(d), 2), round(len(ys) / sr, 2), round(len(yz) / sr, 2)])
        print(f"  [{idx+1:2d}/{n_pairs}] {ws:8s}/{wz:8s}: {d:+6.2f} dB (dur={len(ys)/sr:.2f}/{len(yz)/sr:.2f}s)", flush=True)
    deltas = [r[2] for r in rows]
    res = {
        "voice": voice,
        "n_pairs": n_pairs,
        "passed": passed,
        "min_db": round(float(min(deltas)), 2),
        "mean_db": round(float(np.mean(deltas)), 2),
        "band": "4000-10000Hz",
        "pairs": rows,
    }
    save_json(sdir / "sz_report.json", res)
    print(f">>> [{voice.upper()}] s/z = {passed}/{n_pairs} (min={res['min_db']:+.2f} dB, mean={res['mean_db']:+.2f} dB)", flush=True)


def step_report():
    MUESTRAS_MAESTRA.mkdir(parents=True, exist_ok=True)
    summary = {
        "motor": LORA_REPO_ID,
        "base_model": BASE_MODEL_ID,
        "license": "Apache 2.0 (base + LoRA)",
        "training_data_credits": "CML-TTS (CC BY 4.0) + VoxPopuli (© European Parliament)",
        "sample_rate_hz": 48000,
        "processing": "RAW (recorte clic/silencio extremo + ganancia escalar a -19 dBFS; sin EQ, pitch, compresor ni stretching)",
        "lucia_text": LUCIA_FULL_TEXT,
        "voices": {},
    }
    for v in ["m1", "m2", "m3"]:
        l_rep = load_json(OUT / f"{v}_lucia" / "lucia_report.json")
        sz_rep = load_json(OUT / f"{v}_sz" / "sz_report.json")
        scr_lora = load_json(OUT / f"{v}_screen_lora" / "meta.json")
        scr_fb = load_json(OUT / f"{v}_screen_fallback" / "meta.json")
        if not l_rep and not scr_lora:
            continue
        summary["voices"][v] = {
            "label": VOICES[v]["label"],
            "description": VOICES[v]["desc"],
            "calib_text": CALIB_TEXT,
            "seeds_lora": [
                {
                    "seed": x["seed"],
                    "f0_med": x["ac"]["f0_med"],
                    "mel_st": x["ac"]["mel_st"],
                    "hnr_cc": x["ac"]["hnr_cc"],
                    "sz_int_db": x["sz_internal"]["delta_db"],
                    "asr_err": x["asr_diffs_count"],
                }
                for x in scr_lora.values()
            ],
            "seeds_fallback": [
                {
                    "seed": x["seed"],
                    "base_seed_ref": x.get("base_seed_ref"),
                    "f0_med": x["ac"]["f0_med"],
                    "mel_st": x["ac"]["mel_st"],
                    "hnr_cc": x["ac"]["hnr_cc"],
                    "sz_int_db": x["sz_internal"]["delta_db"],
                    "asr_err": x["asr_diffs_count"],
                }
                for x in scr_fb.values()
            ],
            "lucia": l_rep or None,
            "sz_minimal_pairs": sz_rep or None,
        }
    out_p = MUESTRAS_MAESTRA / "voxcpm_semillas.json"
    save_json(out_p, summary)
    print(f"Saved {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["probe", "screen", "fallback-clone", "lucia", "sz", "report"])
    ap.add_argument("--voice", choices=["m1", "m2", "m3"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=8)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--n-pairs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-lora", action="store_true")
    args = ap.parse_args()

    if args.step == "probe":
        step_probe(args.steps, args.threads)
    elif args.step == "screen":
        step_screen(args.voice, args.start, args.end, args.steps, args.threads, not args.no_lora)
    elif args.step == "fallback-clone":
        step_fallback_clone(args.voice, args.steps, args.threads)
    elif args.step == "lucia":
        step_lucia(args.voice, args.steps, args.threads, args.start, args.end)
    elif args.step == "sz":
        step_sz(args.voice, args.n_pairs, args.steps, args.threads)
    elif args.step == "report":
        step_report()


if __name__ == "__main__":
    main()
