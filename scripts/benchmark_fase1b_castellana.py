#!/usr/bin/env python3
"""FASE 1B: Combina dicción castellana peninsular expresiva (Pocket TTS Castilian 24L,
CC-BY-4.0, con referencias sintéticas `sharvard_m_ref.wav` / `sharvard_ref.wav` CC BY 3.0)
con el timbre sintético propio de Qwen3-TTS (N2/N4, Apache 2.0) mediante
OpenVoice V2 ToneColorConverter (MIT, sin wavmark).

No se clona a ninguna persona real ni se usa audio de ElevenLabs.

Pasos reanudables:
  --step synth-src --voice {garganta,vibrato} --part {passage,dialogue}
  --step sz-src    --voice {garganta,vibrato}
  --step apply-ov2 --voice {garganta,vibrato}
  --step assemble
  --step timbre
"""

import argparse
import json
import math
import re
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_deleite as bd

SC = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d0fce4cf-1853-43ca-83b0-4c4d4971afdb/scratch"
)
SCRATCH_OUT = SC / "fase1b_out"
SCRATCH_PIPER_OUT = SC / "voz_nueva_out"
SCRATCH_B2 = SC / "deleite_wavs" / "B2_afinada.wav"
QWEN_PY = SC / "qwen_venv" / "bin" / "python"
OV2_SCRIPT = SCRATCH_OUT / "ov2_convert.py"
MUESTRAS_NUEVA = ROOT / "muestras" / "nueva"

POCKET_CFG = "hf://inferencekey/pocket-tts-spanish-24l-castilian/config.yaml"
SEEDS = [101, 202, 303]
EXTRA_SEED = 404

SRC_REF = {
    "garganta": SCRATCH_OUT / "sharvard_m_ref.wav",
    "vibrato": SC / "pocket_test" / "sharvard_ref.wav",
}
TGT_REF = {
    "garganta": SCRATCH_OUT / "ref_garganta_clean.wav",
    "vibrato": SCRATCH_OUT / "ref_vibrato_clean.wav",
}
# F0 target adjusted slightly from pilot so post-OV2 median sits squarely on N2 (111.5 Hz) & N4 (209.7 Hz)
OV2_PARAMS = {
    "garganta": {"tau": 0.3, "f0_target": 106.0, "is_male": True, "src_f0_med": 103.4, "f0_p05_floor": 70.0, "hnr_floor": 8.5},
    "vibrato": {"tau": 0.3, "f0_target": 205.0, "is_male": False, "src_f0_med": 173.3, "f0_p05_floor": 125.0, "hnr_floor": 13.5},
}

# Texto 2 (~30 s): diálogo, preguntas, exclamaciones y abundantes z/c castellanas
DIALOGUE_TEXT = """—¿De verdad crees que merece la pena cruzar la plaza con esta tormenta? —preguntó Marcos, alzando la mirada hacia el cielo ceniza.

—¡Claro que sí! —respondió Elena con una sonrisa serena—. Si esperamos a que cese la lluvia, cerrarán la estación y perderemos el último tren hacia Zaragoza.

Marcos dudó un segundo, cerró su abrigo azul y negó con la cabeza.

—¡Qué terquedad la tuya! ¿Has cogido al menos las llaves del buzón?

—¡Por supuesto! Vamos, que se hace tarde."""

DIALOGUE_SEGMENTS = [
    ("¿De verdad crees que merece la pena cruzar la plaza con esta tormenta?", 0.28),
    ("Preguntó Marcos, alzando la mirada hacia el cielo ceniza.", 0.62),
    ("¡Claro que sí!", 0.26),
    ("Respondió Elena con una sonrisa serena.", 0.32),
    ("Si esperamos a que cese la lluvia, cerrarán la estación y perderemos el último tren hacia Zaragoza.", 0.68),
    ("Marcos dudó un segundo, cerró su abrigo azul y negó con la cabeza.", 0.62),
    ("¡Qué terquedad la tuya! ¿Has cogido al menos las llaves del buzón?", 0.62),
    ("¡Por supuesto! Vamos, que se hace tarde.", 0.0),
]


def split_passage_sentences(passage: str) -> list[tuple[str, float]]:
    items = []
    paras = [p.strip() for p in passage.strip().split("\n\n") if p.strip()]
    for pi, p in enumerate(paras):
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
        for si, s in enumerate(sents):
            is_para_end = si == len(sents) - 1
            is_last = (pi == len(paras) - 1) and is_para_end
            if is_last:
                p_sec = 0.0
            elif is_para_end:
                p_sec = [0.84, 0.78, 0.90, 0.80][pi % 4]
            else:
                p_sec = 0.38 if (len(items) % 2 == 0) else 0.46
            items.append((s, p_sec))
    return items


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def norm_words(text: str) -> list[str]:
    t = re.sub(r"\b10\b", "diez", text.lower())
    return re.findall(r"[a-záéíóúüñ0-9]+", t)


def trim_and_fade(wav: np.ndarray, sr: int, pad_ms: int = 50, fade_ms: int = 15, thresh_db: float = -42.0) -> np.ndarray:
    w = wav.astype(np.float32).copy()
    w -= float(np.mean(w))
    pk = float(np.max(np.abs(w)))
    if pk < 1e-6:
        return w
    thr = pk * (10.0 ** (thresh_db / 20.0))
    idx = np.where(np.abs(w) > thr)[0]
    if len(idx) == 0:
        return w
    pad = int(sr * pad_ms / 1000.0)
    s0 = max(0, int(idx[0]) - pad)
    s1 = min(len(w), int(idx[-1]) + pad)
    out = w[s0:s1].copy()
    fade = min(int(sr * fade_ms / 1000.0), len(out) // 4)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def level_dry(wav: np.ndarray, target_dbfs: float = -19.0, peak_cap_dbfs: float = -1.5) -> np.ndarray:
    w = wav.astype(np.float32).copy()
    r = bd.rms_speech(w)
    if r > 1e-6:
        w *= (10.0 ** (target_dbfs / 20.0)) / r
    cap = 10.0 ** (peak_cap_dbfs / 20.0)
    pk = float(np.max(np.abs(w)))
    if pk > cap:
        w *= cap / pk
    return w


def decode_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    tmp = SCRATCH_OUT / "_tmp_asr.wav"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(tmp), wav.astype(np.float32), sr)
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(tmp), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(p.stdout, dtype=np.float32)


def asr_diff(wm, wav: np.ndarray, sr: int, expected: str):
    a16 = decode_16k(wav, sr)
    segs, _ = wm.transcribe(a16, language="es", beam_size=5, vad_filter=False)
    hyp = " ".join(s.text.strip() for s in segs)
    ref_w = norm_words(expected)
    hyp_w = norm_words(hyp)
    sm = SequenceMatcher(None, ref_w, hyp_w)
    diffs = [
        [t, " ".join(ref_w[i1:i2]), " ".join(hyp_w[j1:j2])]
        for t, i1, i2, j1, j2 in sm.get_opcodes()
        if t != "equal"
    ]
    return hyp, diffs, len(ref_w)


def measure_acoustics(wav: np.ndarray, sr: int, is_male: bool, wm=None, expected: str | None = None, sent_wavs=None, sent_texts=None) -> dict:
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

    sp_rms = bd.rms_speech(wav)
    win_p = int(0.010 * sr)
    fr = np.array([float(np.sqrt(np.mean(wav[i * win_p : (i + 1) * win_p] ** 2))) for i in range(max(1, len(wav) // win_p))])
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

    res = {
        "sr": int(sr),
        "dur": round(dur, 2),
        "f0_med": round(f0_med, 1),
        "f0_p05": round(f0_p05, 1),
        "f0_min": round(f0_min, 1),
        "mel_st": round(mel_st, 2),
        "hnr_cc": round(hnr_cc, 2),
        "pause_mean": round(pm, 2),
        "pause_cv": round(pcv, 2),
        "ratio_2_5": round(r25, 2),
        "ratio_box": round(rbox, 2),
    }

    if sent_wavs and sent_texts:
        sstats, sdbs = [], []
        for sw, txt in zip(sent_wavs, sent_texts):
            sdbs.append(20.0 * math.log10(max(bd.rms_speech(sw), 1e-9)))
            ss = parselmouth.Sound(sw.astype(np.float64), sampling_frequency=sr)
            sf0 = ss.to_pitch(time_step=0.01, pitch_floor=pf, pitch_ceiling=pc).selected_array["frequency"]
            sv = sf0[sf0 > 0]
            if len(sv):
                sm_med = float(np.median(sv))
                tail = sv[int(len(sv) * 0.70):] if len(sv) > 6 else sv
                sstats.append({
                    "text": txt[:52],
                    "med": round(sm_med, 1),
                    "p05": round(float(np.percentile(sv, 5)), 1),
                    "min": round(float(sv.min()), 1),
                    "tail_min": round(float(tail.min()), 1),
                    "mel_st": round(float(np.std(12.0 * np.log2(sv / sm_med))), 2),
                })
        res["sent_stats"] = sstats
        res["vol_sd"] = round(float(np.std(sdbs)) if len(sdbs) > 1 else 0.0, 2)

    if wm is not None and expected is not None:
        hyp, diffs, nw = asr_diff(wm, wav, sr, expected)
        res["ppm"] = round(nw / (dur / 60.0), 1) if dur > 0 else 0.0
        res["asr_hyp"] = hyp
        res["asr_diffs_count"] = len(diffs)
        res["asr_diffs"] = diffs
    elif expected is not None:
        res["ppm"] = round(len(norm_words(expected)) / (dur / 60.0), 1) if dur > 0 else 0.0
    return res


def sibilant_db_4_10k(wav: np.ndarray, sr: int) -> float:
    upper = min(10000.0, sr * 0.48)
    win = int(0.025 * sr)
    hop = int(0.005 * sr)
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    band = (freqs >= 4000.0) & (freqs <= upper)
    es = [
        float(np.mean((np.abs(np.fft.rfft(wav[i : i + win] * hann)) ** 2)[band]))
        for i in range(0, max(1, len(wav) - win), hop)
    ]
    return 10.0 * math.log10(max(float(np.percentile(es, 98)), 1e-12)) if es else -100.0


def extract_mfcc_mean(wav: np.ndarray, sr: int) -> np.ndarray:
    a16 = decode_16k(wav, sr)
    snd = parselmouth.Sound(a16.astype(np.float64), sampling_frequency=16000)
    mfcc = snd.to_mfcc(number_of_coefficients=20, window_length=0.025, time_step=0.010)
    arr = mfcc.to_array()
    win = int(0.025 * 16000)
    hop = int(0.010 * 16000)
    en = np.array([
        float(np.sqrt(np.mean(a16[k * hop : k * hop + win] ** 2))) if k * hop < len(a16) else 0.0
        for k in range(arr.shape[1])
    ])
    mask = en > (float(np.percentile(en, 35)) if len(en) else 0.0)
    c = arr[1:20, mask] if np.any(mask) else arr[1:20, :]
    return np.mean(c, axis=1).astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 1e-9 and nb > 1e-9 else 0.0


def step_synth_src(voice: str, part: str, start: int = 0, end: int = 99):
    from faster_whisper import WhisperModel
    from pocket_tts import TTSModel

    cfg = OV2_PARAMS[voice]
    is_m = cfg["is_male"]
    src_f0_med = cfg["src_f0_med"]
    items = split_passage_sentences(bd.PASSAGE) if part == "passage" else DIALOGUE_SEGMENTS
    end = min(end, len(items))

    wm = WhisperModel("small", device="cpu", compute_type="int8")
    m = TTSModel.load_model(config=POCKET_CFG)
    sr = m.sample_rate
    vs = m.get_state_for_audio_prompt(str(SRC_REF[voice]), truncate=False)

    src_dir = SCRATCH_OUT / "vc_src" / voice
    src_dir.mkdir(parents=True, exist_ok=True)
    meta_path = SCRATCH_OUT / f"src_{voice}_{part}_meta.json"
    meta = load_json(meta_path)
    print(f"\n=== SYNTH CASTILIAN SRC · {voice.upper()} · {part.upper()} [{start}:{end}]/{len(items)} (×3+ tomas) ===", flush=True)

    for idx in range(start, end):
        txt, p_sec = items[idx]
        out_wav = src_dir / f"{part}_{idx:02d}.wav"
        n_words = max(1, len(norm_words(txt)))
        cands = []
        tot_gen = 0.0
        seeds_to_try = list(SEEDS)
        si = 0
        while si < len(seeds_to_try):
            sd = seeds_to_try[si]
            si += 1
            torch.manual_seed(sd)
            t0 = time.perf_counter()
            y = m.generate_audio(vs, txt, copy_state=True).float().cpu().numpy().reshape(-1)
            dt = time.perf_counter() - t0
            tot_gen += dt
            y = level_dry(trim_and_fade(y, sr, pad_ms=50, fade_ms=15))
            ac = measure_acoustics(y, sr, is_m, wm, txt)
            dur_ok = (n_words * 0.16) <= ac["dur"] <= max(2.8, n_words * 0.85)
            f0_delta_st = abs(12.0 * math.log2(ac["f0_med"] / src_f0_med)) if ac["f0_med"] > 0 else 99.0
            stable = (
                ac["asr_diffs_count"] == 0
                and dur_ok
                and f0_delta_st <= 2.6
                and ac["f0_p05"] >= cfg["f0_p05_floor"]
                and ac["hnr_cc"] >= cfg["hnr_floor"]
            )
            cands.append({
                "seed": sd,
                "wav": y,
                "dur": ac["dur"],
                "gen_sec": round(dt, 2),
                "f0_med": ac["f0_med"],
                "f0_p05": ac["f0_p05"],
                "f0_min": ac["f0_min"],
                "mel_st": ac["mel_st"],
                "hnr_cc": ac["hnr_cc"],
                "asr_err": ac["asr_diffs_count"],
                "asr_diffs": ac["asr_diffs"],
                "f0_delta_st": round(f0_delta_st, 2),
                "dur_ok": dur_ok,
                "stable": stable,
            })
            if si == len(SEEDS) and all(c["asr_err"] > 0 for c in cands):
                seeds_to_try.append(EXTRA_SEED)

        def rank_key(c):
            return (
                c["stable"],
                c["asr_err"] == 0,
                -c["asr_err"],
                c["dur_ok"],
                min(c["mel_st"], 4.8) if c["stable"] else -c["f0_delta_st"],
                c["hnr_cc"],
            )

        best = max(cands, key=rank_key)
        sf.write(str(out_wav), best["wav"], sr)
        meta[str(idx)] = {
            "text": txt,
            "pause_after_s": p_sec,
            "chosen_seed": best["seed"],
            "stable": best["stable"],
            "dur": best["dur"],
            "chosen_gen_sec": best["gen_sec"],
            "all_takes_gen_sec": round(tot_gen, 2),
            "f0_med": best["f0_med"],
            "f0_p05": best["f0_p05"],
            "f0_min": best["f0_min"],
            "mel_st": best["mel_st"],
            "hnr_cc": best["hnr_cc"],
            "asr_err": best["asr_err"],
            "asr_diffs": best["asr_diffs"],
            "takes_summary": [
                {"seed": c["seed"], "dur": c["dur"], "f0_med": c["f0_med"], "f0_p05": c["f0_p05"], "mel_st": c["mel_st"], "hnr_cc": c["hnr_cc"], "asr_err": c["asr_err"], "stable": c["stable"]}
                for c in cands
            ],
        }
        save_json(meta_path, meta)
        print(
            f"  [{idx+1:2d}/{len(items)}] seed={best['seed']} st={best['stable']} dur={best['dur']:.2f}s | "
            f"F0={best['f0_med']}Hz(p05={best['f0_p05']}) Mel={best['mel_st']}st HNR={best['hnr_cc']}dB ASR={best['asr_err']} | {txt[:46]}",
            flush=True,
        )


def step_sz_src(voice: str):
    from pocket_tts import TTSModel

    m = TTSModel.load_model(config=POCKET_CFG)
    sr = m.sample_rate
    vs = m.get_state_for_audio_prompt(str(SRC_REF[voice]), truncate=False)
    sz_dir = SCRATCH_OUT / "vc_src" / voice / "sz"
    sz_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== GENERANDO 12 PARES s/z ORIGEN CASTELLANO: {voice.upper()} ===", flush=True)
    for idx, (ws, wz) in enumerate(bd.MINIMAL_PAIRS):
        torch.manual_seed(101)
        ys = m.generate_audio(vs, f"Digo {ws}.", copy_state=True).float().cpu().numpy().reshape(-1)
        torch.manual_seed(101)
        yz = m.generate_audio(vs, f"Digo {wz}.", copy_state=True).float().cpu().numpy().reshape(-1)
        sf.write(str(sz_dir / f"{ws}.wav"), ys, sr)
        sf.write(str(sz_dir / f"{wz}.wav"), yz, sr)
        d = sibilant_db_4_10k(ys, sr) - sibilant_db_4_10k(yz, sr)
        print(f"  [{idx+1:2d}/12] {ws:8s}/{wz:8s}: {d:+6.2f} dB (src)", flush=True)


def step_apply_ov2(voice: str):
    cfg = OV2_PARAMS[voice]
    src_dir = SCRATCH_OUT / "vc_src" / voice
    tgt_dir = SCRATCH_OUT / "vc_out" / voice
    tgt_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for part, items in [("passage", split_passage_sentences(bd.PASSAGE)), ("dialogue", DIALOGUE_SEGMENTS)]:
        for idx in range(len(items)):
            jobs.append({"in": str(src_dir / f"{part}_{idx:02d}.wav"), "out": str(tgt_dir / f"{part}_{idx:02d}.wav")})
    for ws, wz in bd.MINIMAL_PAIRS:
        jobs.append({"in": str(src_dir / "sz" / f"{ws}.wav"), "out": str(tgt_dir / "sz" / f"{ws}.wav")})
        jobs.append({"in": str(src_dir / "sz" / f"{wz}.wav"), "out": str(tgt_dir / "sz" / f"{wz}.wav")})

    man_path = SCRATCH_OUT / f"ov2_manifest_{voice}.json"
    save_json(man_path, jobs)
    cmd = [
        str(QWEN_PY),
        str(OV2_SCRIPT),
        "--src-ref", str(SRC_REF[voice]),
        "--tgt-ref", str(TGT_REF[voice]),
        "--manifest", str(man_path),
        "--tau", str(cfg["tau"]),
        "--f0-target", str(cfg["f0_target"]),
        "--align-src-ref-f0",
        "--threads", "4",
    ]
    if cfg["is_male"]:
        cmd.append("--is-male")
    print(f"\n=== CONVIRTIENDO {len(jobs)} ARCHIVOS CON OPENVOICE V2 (MIT): {voice.upper()} ===", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    dt = time.perf_counter() - t0
    meta_ov2 = load_json(SCRATCH_OUT / "ov2_timings.json")
    meta_ov2[voice] = {"wall_sec": round(dt, 2), "n_files": len(jobs), "tau": cfg["tau"], "f0_target": cfg["f0_target"]}
    save_json(SCRATCH_OUT / "ov2_timings.json", meta_ov2)


def export_mp3(wav: np.ndarray, sr: int, mp3_path: Path):
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    tw = SCRATCH_OUT / f"{mp3_path.stem}.wav"
    sf.write(str(tw), wav.astype(np.float32), sr)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tw), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
        check=True,
    )
    print(f"Exported {mp3_path} ({mp3_path.stat().st_size} bytes)", flush=True)


def step_assemble():
    from faster_whisper import WhisperModel

    wm = WhisperModel("small", device="cpu", compute_type="int8")
    ov2_timings = load_json(SCRATCH_OUT / "ov2_timings.json")
    report = {
        "pipeline": "Pocket TTS Castilian 24L (CC-BY-4.0) + sharvard_m/f refs (CC BY 3.0) -> Praat PSOLA F0 align -> OpenVoice V2 ToneColorConverter (MIT, tau=0.3) -> Qwen3-TTS target refs (Apache 2.0)",
        "dialogue_text": DIALOGUE_TEXT,
        "voices": {},
    }

    for voice, mp3_name in [
        ("garganta", "N5_garganta_castellana.mp3"),
        ("vibrato", "N6_vibrato_castellana.mp3"),
    ]:
        is_m = OV2_PARAMS[voice]["is_male"]
        vc_dir = SCRATCH_OUT / "vc_out" / voice
        src_dir = SCRATCH_OUT / "vc_src" / voice
        t_parts = {}
        sr = 22050
        for part, items, exp_text in [
            ("passage", split_passage_sentences(bd.PASSAGE), bd.PASSAGE),
            ("dialogue", DIALOGUE_SEGMENTS, " ".join(s for s, _ in DIALOGUE_SEGMENTS)),
        ]:
            meta = load_json(SCRATCH_OUT / f"src_{voice}_{part}_meta.json")
            segs, s_segs, swavs, stxts = [], [], [], []
            gen_chosen = gen_all = 0.0
            for idx, (txt, p_sec) in enumerate(items):
                pw, sr = sf.read(str(vc_dir / f"{part}_{idx:02d}.wav"))
                pw = level_dry(trim_and_fade(pw.astype(np.float32), sr, pad_ms=50, fade_ms=15))
                segs.append(pw)
                swavs.append(pw)
                stxts.append(txt)
                # Also assemble source-only full wav for timbre comparison
                spw, ssr = sf.read(str(src_dir / f"{part}_{idx:02d}.wav"))
                s_segs.append(spw.astype(np.float32))
                if p_sec > 0:
                    segs.append(np.zeros(int(sr * p_sec), dtype=np.float32))
                    s_segs.append(np.zeros(int(ssr * p_sec), dtype=np.float32))
                gen_chosen += float(meta[str(idx)]["chosen_gen_sec"])
                gen_all += float(meta[str(idx)]["all_takes_gen_sec"])
            part_wav = np.concatenate(segs)
            sf.write(str(SCRATCH_OUT / f"{voice}_vc_{part}_full.wav"), part_wav, sr)
            sf.write(str(SCRATCH_OUT / f"{voice}_src_{part}_full.wav"), np.concatenate(s_segs), 24000)
            ac = measure_acoustics(part_wav, sr, is_m, wm, exp_text, swavs, stxts)
            ac["src_gen_chosen_sec"] = round(gen_chosen, 2)
            ac["src_gen_all_takes_sec"] = round(gen_all, 2)
            ac["src_rtf_1take"] = round(gen_chosen / max(ac["dur"], 1e-3), 2)
            ac["src_rtf_all_takes"] = round(gen_all / max(ac["dur"], 1e-3), 2)
            t_parts[part] = (part_wav, ac)
            print(
                f"[{voice.upper()} VC · {part}] dur={ac['dur']}s ppm={ac['ppm']} F0={ac['f0_med']}Hz(p05={ac['f0_p05']}, min={ac['f0_min']}) "
                f"Mel={ac['mel_st']}st HNR={ac['hnr_cc']}dB Pausa={ac['pause_mean']}s(CV={ac['pause_cv']}) "
                f"2-5k={ac['ratio_2_5']:+.2f} Box={ac['ratio_box']:+.2f} VolSD={ac['vol_sd']} ASR_err={ac['asr_diffs_count']}",
                flush=True,
            )
            if ac["asr_diffs"]:
                print(f"    ASR diffs: {ac['asr_diffs']}", flush=True)

        # Post-VC 12 minimal pairs s/z!
        sz_pairs = []
        passed = 0
        for ws, wz in bd.MINIMAL_PAIRS:
            ys, sr1 = sf.read(str(vc_dir / "sz" / f"{ws}.wav"))
            yz, sr2 = sf.read(str(vc_dir / "sz" / f"{wz}.wav"))
            d = sibilant_db_4_10k(ys.astype(np.float32), sr1) - sibilant_db_4_10k(yz.astype(np.float32), sr2)
            if d >= 4.0:
                passed += 1
            sz_pairs.append([ws, wz, round(float(d), 2)])
        deltas = [p[2] for p in sz_pairs]
        sz_obj = {
            "passed": passed,
            "min_db": round(float(min(deltas)), 2),
            "mean_db": round(float(np.mean(deltas)), 2),
            "band": "4000-10000Hz",
            "pairs": sz_pairs,
        }
        print(f"  >>> [{voice.upper()} POST-VC] s/z = {passed}/12 (min={sz_obj['min_db']:+.2f} dB, mean={sz_obj['mean_db']:+.2f} dB)", flush=True)

        # Combine Texto 1 + 2.0 s pause + Texto 2
        full_wav = np.concatenate([
            t_parts["passage"][0],
            np.zeros(int(2.0 * sr), dtype=np.float32),
            t_parts["dialogue"][0],
        ])
        export_mp3(full_wav, sr, MUESTRAS_NUEVA / mp3_name)
        comb = measure_acoustics(full_wav, sr, is_m)

        # Also measure source-only s/z for transparent comparison
        sz_src_passed = 0
        sz_src_deltas = []
        for ws, wz in bd.MINIMAL_PAIRS:
            ys, sr1 = sf.read(str(src_dir / "sz" / f"{ws}.wav"))
            yz, sr2 = sf.read(str(src_dir / "sz" / f"{wz}.wav"))
            d = sibilant_db_4_10k(ys.astype(np.float32), sr1) - sibilant_db_4_10k(yz.astype(np.float32), sr2)
            if d >= 4.0:
                sz_src_passed += 1
            sz_src_deltas.append(d)

        report["voices"][voice] = {
            "mp3": mp3_name,
            "mp3_bytes": (MUESTRAS_NUEVA / mp3_name).stat().st_size,
            "ov2_params": OV2_PARAMS[voice],
            "ov2_timing": ov2_timings.get(voice, {}),
            "passage": t_parts["passage"][1],
            "dialogue": t_parts["dialogue"][1],
            "combined_dur_s": comb["dur"],
            "combined_f0_med": comb["f0_med"],
            "combined_mel_st": comb["mel_st"],
            "combined_hnr_cc": comb["hnr_cc"],
            "sz_post_vc": sz_obj,
            "sz_src_passed": sz_src_passed,
            "sz_src_min_db": round(float(min(sz_src_deltas)), 2),
            "sz_src_mean_db": round(float(np.mean(sz_src_deltas)), 2),
        }

    save_json(SCRATCH_OUT / "fase1b_report.json", report)
    print(f"\nSaved {SCRATCH_OUT / 'fase1b_report.json'}", flush=True)


def step_timbre():
    wav_paths = {
        "N5_garganta_vc": str(SCRATCH_OUT / "garganta_vc_passage_full.wav"),
        "SRC_garganta_pocket": str(SCRATCH_OUT / "garganta_src_passage_full.wav"),
        "N6_vibrato_vc": str(SCRATCH_OUT / "vibrato_vc_passage_full.wav"),
        "SRC_vibrato_pocket": str(SCRATCH_OUT / "vibrato_src_passage_full.wav"),
        "N2_garganta_qwen": str(SCRATCH_OUT / "_cmp_n2.wav"),
        "N4_vibrato_qwen": str(SCRATCH_OUT / "_cmp_n4.wav"),
        "N1b_garganta_piper": str(SCRATCH_PIPER_OUT / "N1b_garganta_piper.wav"),
        "Valeria_B2_afinada": str(SCRATCH_B2),
    }
    for k, mp3 in [("N2_garganta_qwen", MUESTRAS_NUEVA / "N2_garganta_qwen.mp3"), ("N4_vibrato_qwen", MUESTRAS_NUEVA / "N4_vibrato_qwen.mp3")]:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ac", "1", "-ar", "24000", wav_paths[k]], check=True)
    for name, src in [("N2", wav_paths["N2_garganta_qwen"]), ("N4", wav_paths["N4_vibrato_qwen"])]:
        w, sr = sf.read(src)
        mid = len(w) // 2
        sf.write(str(SCRATCH_OUT / f"_cmp_{name}_h1.wav"), w[:mid], sr)
        sf.write(str(SCRATCH_OUT / f"_cmp_{name}_h2.wav"), w[mid:], sr)
        wav_paths[f"{name}_h1"] = str(SCRATCH_OUT / f"_cmp_{name}_h1.wav")
        wav_paths[f"{name}_h2"] = str(SCRATCH_OUT / f"_cmp_{name}_h2.wav")

    code = r"""
import json, subprocess, sys, numpy as np, torch
from transformers import AutoFeatureExtractor, WavLMForXVector
wav_map = json.loads(sys.argv[1])
out_p = sys.argv[2]
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()
res = {}
for k, p in wav_map.items():
    raw = subprocess.run(["ffmpeg","-v","error","-i",p,"-ac","1","-ar","16000","-f","f32le","-"],capture_output=True,check=True).stdout
    w = np.frombuffer(raw, dtype=np.float32)[:16000*20]
    inp = fe(w, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        e = sv(**inp).embeddings[0].cpu().numpy()
    e = e / (np.linalg.norm(e) + 1e-9)
    res[k] = e.tolist()
open(out_p, "w").write(json.dumps(res))
"""
    emb_json = SCRATCH_OUT / "_wavlm_embs.json"
    subprocess.run([str(QWEN_PY), "-c", code, json.dumps(wav_paths), str(emb_json)], check=True)
    embs = {k: np.array(v, dtype=np.float32) for k, v in json.loads(emb_json.read_text()).items()}
    mfccs = {k: extract_mfcc_mean(*sf.read(p)) for k, p in wav_paths.items()}
    f0s = {}
    for k, p in wav_paths.items():
        w, sr = sf.read(p)
        is_m = ("garganta" in k) or ("N2" in k) or ("N1b" in k)
        f0s[k] = measure_acoustics(w.astype(np.float32), sr, is_m)["f0_med"]

    def pm(a, b):
        return {
            "a": a,
            "b": b,
            "wavlm_sv_cos": round(float(np.dot(embs[a], embs[b])), 4),
            "mfcc19_cos": round(cosine_sim(mfccs[a], mfccs[b]), 4),
            "f0_a_hz": f0s[a],
            "f0_b_hz": f0s[b],
            "delta_f0_st": round(12.0 * math.log2(f0s[a] / f0s[b]), 2) if f0s[a] > 0 and f0s[b] > 0 else 0.0,
        }

    tbl = [
        pm("N5_garganta_vc", "N2_garganta_qwen"),
        pm("SRC_garganta_pocket", "N2_garganta_qwen"),
        pm("N5_garganta_vc", "SRC_garganta_pocket"),
        pm("N5_garganta_vc", "N1b_garganta_piper"),
        pm("N5_garganta_vc", "N4_vibrato_qwen"),
        pm("N2_h1", "N2_h2"),
        pm("N6_vibrato_vc", "N4_vibrato_qwen"),
        pm("SRC_vibrato_pocket", "N4_vibrato_qwen"),
        pm("N6_vibrato_vc", "SRC_vibrato_pocket"),
        pm("N6_vibrato_vc", "Valeria_B2_afinada"),
        pm("N6_vibrato_vc", "N2_garganta_qwen"),
        pm("N4_h1", "N4_h2"),
    ]
    rep = load_json(SCRATCH_OUT / "fase1b_report.json")
    rep["timbre_similarity"] = tbl
    save_json(SCRATCH_OUT / "fase1b_report.json", rep)
    print("\n=== PARECIDO DE TIMBRE OBJETIVO (WavLM-SV + MFCC-19 + ΔF0) ===", flush=True)
    for r in tbl:
        print(f"  {r['a']:20s} vs {r['b']:20s} | WavLM={r['wavlm_sv_cos']:.4f} | MFCC={r['mfcc19_cos']:.4f} | F0={r['f0_a_hz']}/{r['f0_b_hz']}Hz ({r['delta_f0_st']:+.2f}st)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["synth-src", "sz-src", "apply-ov2", "assemble", "timbre"])
    ap.add_argument("--voice", choices=["garganta", "vibrato"])
    ap.add_argument("--part", choices=["passage", "dialogue"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=99)
    args = ap.parse_args()

    if args.step == "synth-src":
        step_synth_src(args.voice, args.part, args.start, args.end)
    elif args.step == "sz-src":
        step_sz_src(args.voice)
    elif args.step == "apply-ov2":
        step_apply_ov2(args.voice)
    elif args.step == "assemble":
        step_assemble()
    elif args.step == "timbre":
        step_timbre()


if __name__ == "__main__":
    main()
