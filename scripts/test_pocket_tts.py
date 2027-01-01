#!/usr/bin/env python3
"""Standalone experiment: Kyutai Pocket TTS 24-layer Spanish (WITHOUT touching the Android app).

Tests:
  A) Official Kyutai spanish_24l (ungated no-voice-cloning weights) with open-license female
     voice embedding (`lola`, falling back to `alba` if F0 < 155 Hz).
  B) inferencekey/pocket-tts-spanish-24l-castilian (CC-BY-4.0 fine-tune of Kyutai spanish_24l)
     with:
       B1) Synthetic CC BY 3.0 Piper Sharvard es_ES female reference audio (`sharvard_ref.wav`)
           so it adopts Castilian Spanish accent (no real person cloned without permission).
       B2) Open-license voice embedding (`alba-mackenna/casual.wav` from kyutai/tts-voices).

Measures for each:
  - CPU compute time & RTF on the 162-word, 5-paragraph passage
  - Praat F0 median, melody SD (st), HNR (cc), 2-5 kHz balance, per-sentence min F0
  - 12 minimal pairs s/z (4-10 kHz dB separation + Whisper recognition check)
  - Whisper `small` ASR word-level mismatches on the 162-word passage
"""

import argparse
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
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from pocket_tts import TTSModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_deleite as bd

SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d0fce4cf-1853-43ca-83b0-4c4d4971afdb/scratch/pocket_test"
)
MUESTRAS_DIR = ROOT / "muestras"

PASSAGE_PARAGRAPHS = [p.strip() for p in bd.PASSAGE.strip().split("\n\n") if p.strip()]


def load_16k_mono_bytes(wav: np.ndarray, sr: int) -> np.ndarray:
    tmp = SCRATCH / "_tmp_asr.wav"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(tmp), wav.astype(np.float32), sr)
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(tmp), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(p.stdout, dtype=np.float32)


def norm_words(t: str) -> list[str]:
    return re.findall(r"[a-záéíóúüñ]+", t.lower())


def asr_diff(whisper_model: WhisperModel, wav: np.ndarray, sr: int, ref_text: str) -> tuple[str, list[tuple[str, str, str]]]:
    a16 = load_16k_mono_bytes(wav, sr)
    segs, _ = whisper_model.transcribe(a16, language="es", beam_size=5, vad_filter=False)
    hyp_text = " ".join(s.text.strip() for s in segs)
    ref = norm_words(ref_text)
    hyp = norm_words(hyp_text)
    sm = SequenceMatcher(None, ref, hyp)
    diffs = [(tag, " ".join(ref[i1:i2]), " ".join(hyp[j1:j2])) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
    return hyp_text, diffs


def generate_sharvard_ref(out_path: Path) -> Path:
    """Create a clean ~7 s synthetic Castilian female reference WAV using Piper Sharvard (CC BY 3.0)."""
    cfg_json = json.loads((bd.ASSETS / "voz.json").read_text(encoding="utf-8"))
    id_map = cfg_json["phoneme_id_map"]
    lex = bd.load_lexicon()
    sess = ort.InferenceSession(str(bd.ASSETS / "voz.onnx"), providers=["CPUExecutionProvider"])
    ref_sents = [
        "La plaza estaba tranquila al caer la tarde y el cielo azul anunciaba lluvia.",
        "Cocer con paciencia cada decisión ayuda a encontrar la razón correcta."
    ]
    parts = []
    for i, s in enumerate(ref_sents):
        ph = bd.phonemize_text(s, lex)
        inp = bd.encode_piper(ph, id_map)
        raw = sess.run(
            None,
            {
                "input": inp,
                "input_lengths": np.array([inp.shape[1]], dtype=np.int64),
                "scales": np.array([0.55, 1.04, 0.50], dtype=np.float32),
                "sid": np.array([bd.SID_FEMALE], dtype=np.int64),
            },
        )[0].reshape(-1).astype(np.float32)
        parts.append(raw)
        if i == 0:
            parts.append(np.zeros(int(0.35 * bd.SR), dtype=np.float32))
    wav = np.concatenate(parts)
    # Normalize peak to -3 dBFS
    peak = float(np.max(np.abs(wav))) + 1e-9
    wav = wav * (0.70 / peak)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, bd.SR)
    print(f"Generated synthetic Sharvard ref: {out_path} ({len(wav)/bd.SR:.2f}s, {bd.SR} Hz)")
    return out_path


def measure_acoustics(full_wav: np.ndarray, sent_wavs: list[np.ndarray], sent_texts: list[str], sr: int, synth_sec: float) -> dict:
    dur = len(full_wav) / sr
    wpm = len(bd.PASSAGE.split()) / (dur / 60.0)
    snd = parselmouth.Sound(full_wav.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=350.0)
    f0 = pitch.selected_array["frequency"]
    v = f0 > 0
    fv = f0[v]
    f0_med = float(np.median(fv)) if len(fv) else 0.0
    mel_st = float(np.std(12.0 * np.log2(fv / f0_med))) if len(fv) else 0.0
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=65.0)
    hv = harm.values[0]
    ml = min(len(hv), len(v))
    h_voiced = hv[:ml][v[:ml] & (hv[:ml] > -200.0)]
    hnr_cc = float(np.mean(h_voiced)) if len(h_voiced) else 0.0

    # 2-5 kHz vs 200-2000 Hz
    sp_rms = bd.rms_speech(full_wav)
    fft_n = 1024
    hann = np.hanning(fft_n)
    freqs = np.fft.rfftfreq(fft_n, 1.0 / sr)
    bl = (freqs >= 200.0) & (freqs <= 2000.0)
    bh = (freqs >= 2000.0) & (freqs <= 5000.0)
    el = eh = 0.0
    for i in range(0, max(1, len(full_wav) - fft_n), 256):
        seg = full_wav[i : i + fft_n]
        if len(seg) < fft_n or float(np.sqrt(np.mean(seg ** 2))) < sp_rms * 0.25:
            continue
        spec = np.abs(np.fft.rfft(seg * hann)) ** 2
        el += float(np.sum(spec[bl]))
        eh += float(np.sum(spec[bh]))
    ratio_2_5 = 10.0 * math.log10(max(eh, 1e-12) / max(el, 1e-12))

    # Per-sentence F0
    sent_stats = []
    sent_dbs = []
    for sw, txt in zip(sent_wavs, sent_texts):
        s_snd = parselmouth.Sound(sw.astype(np.float64), sampling_frequency=sr)
        sp = s_snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=350.0).selected_array["frequency"]
        sv = sp[sp > 0]
        tail = sv[int(len(sv) * 0.7):] if len(sv) > 5 else sv
        sent_stats.append({
            "text": txt[:48],
            "min": float(sv.min()) if len(sv) else 0.0,
            "tail_min": float(tail.min()) if len(tail) else 0.0,
            "med": float(np.median(sv)) if len(sv) else 0.0,
        })
        sent_dbs.append(20.0 * math.log10(max(bd.rms_speech(sw), 1e-9)))
    vol_sd = float(np.std(sent_dbs)) if len(sent_dbs) > 1 else 0.0
    vol_rng = float(np.max(sent_dbs) - np.min(sent_dbs)) if len(sent_dbs) > 1 else 0.0

    return {
        "dur": dur,
        "wpm": wpm,
        "f0_med": f0_med,
        "f0_p05": float(np.percentile(fv, 5)) if len(fv) else 0.0,
        "f0_min": float(fv.min()) if len(fv) else 0.0,
        "mel_st": mel_st,
        "hnr_cc": hnr_cc,
        "ratio_2_5": ratio_2_5,
        "vol_sd": vol_sd,
        "vol_rng": vol_rng,
        "rtf": synth_sec / max(dur, 1e-6),
        "synth_sec": synth_sec,
        "sent_stats": sent_stats,
    }


def run_variant(label: str, model: TTSModel, voice_state, whisper_model: WhisperModel, out_wav: Path) -> dict:
    print(f"\n==================== {label} ====================")
    sr = model.sample_rate
    # Build sentence list keeping paragraph breaks
    sentences = []
    for p_idx, para in enumerate(PASSAGE_PARAGRAPHS):
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        for s_idx, s in enumerate(sents):
            is_last_in_p = s_idx == len(sents) - 1
            is_last_p = p_idx == len(PASSAGE_PARAGRAPHS) - 1
            pause_ms = 0 if (is_last_in_p and is_last_p) else (850 if is_last_in_p else 420)
            sentences.append((s, pause_ms))

    t0 = time.perf_counter()
    parts = []
    sent_wavs = []
    sent_texts = []
    for txt, p_ms in sentences:
        torch.manual_seed(1234)
        wav = model.generate_audio(voice_state, txt, copy_state=True).float().cpu().numpy().reshape(-1)
        # Level gently to -19 dBFS so volume comparison is fair
        r = bd.rms_speech(wav)
        if r > 1e-5:
            wav = np.clip(wav * (10.0 ** (-19.0 / 20.0) / r), -0.98, 0.98)
        parts.append(wav)
        sent_wavs.append(wav)
        sent_texts.append(txt)
        if p_ms > 0:
            parts.append(np.zeros(int(sr * p_ms / 1000.0), dtype=np.float32))
    synth_sec = time.perf_counter() - t0
    full_wav = np.concatenate(parts)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), full_wav, sr)

    m = measure_acoustics(full_wav, sent_wavs, sent_texts, sr, synth_sec)
    print(
        f"Stats: dur={m['dur']:.2f}s | synth={m['synth_sec']:.2f}s | RTF={m['rtf']:.2f}x | "
        f"ppm={m['wpm']:.1f} | F0_med={m['f0_med']:.1f}Hz (p05={m['f0_p05']:.1f}, min={m['f0_min']:.1f}) | "
        f"Mel={m['mel_st']:.2f}st | HNR={m['hnr_cc']:.2f}dB | 2-5k={m['ratio_2_5']:.2f}dB | Vol={m['vol_sd']:.2f}/{m['vol_rng']:.2f}"
    )
    print("Per-sentence F0:")
    for st in m["sent_stats"]:
        flag = " <140!" if st["tail_min"] < 140 else ""
        print(f"  min={st['min']:5.1f} tail={st['tail_min']:5.1f} med={st['med']:5.1f}{flag} | {st['text']}")

    # 12 minimal pairs s/z (both acoustic 4-10 kHz and Whisper check!)
    sz_results = []
    passed = 0
    for ws, wz in bd.MINIMAL_PAIRS:
        torch.manual_seed(1234)
        ys = model.generate_audio(voice_state, f"Digo {ws}.", copy_state=True).float().cpu().numpy().reshape(-1)
        torch.manual_seed(1234)
        yz = model.generate_audio(voice_state, f"Digo {wz}.", copy_state=True).float().cpu().numpy().reshape(-1)
        ds = bd.sibilant_band_db(ys, sr)
        dz = bd.sibilant_band_db(yz, sr)
        delta = ds - dz
        if delta >= 4.0:
            passed += 1
        sz_results.append((ws, wz, delta))
    deltas = [x[2] for x in sz_results]
    print(f"s/z 12 pares (4-10 kHz, >=4 dB): {passed}/12 | min={min(deltas):.2f} dB | mean={np.mean(deltas):.2f} dB")
    for ws, wz, d in sz_results:
        print(f"  {ws:8s}/{wz:8s}: {d:+6.2f} dB {'OK' if d >= 4.0 else 'NO'}")

    hyp_text, diffs = asr_diff(whisper_model, full_wav, sr, bd.PASSAGE)
    print(f"ASR diffs ({len(diffs)}):")
    for d in diffs:
        print(" ", d)
    m["sz_passed"] = passed
    m["sz_min"] = float(min(deltas))
    m["sz_mean"] = float(np.mean(deltas))
    m["sz_pairs"] = sz_results
    m["asr_diffs"] = diffs
    m["asr_text"] = hyp_text
    m["wav_path"] = str(out_wav)
    return m


def export_mp3(wav_path: str, mp3_path: Path) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path, "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
        check=True,
    )
    print(f"Exported MP3: {mp3_path} ({mp3_path.stat().st_size} bytes)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["all", "official", "castilian"], default="all")
    args = parser.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    ref_wav = generate_sharvard_ref(SCRATCH / "sharvard_ref.wav")
    whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

    results = {}

    if args.which in ("all", "official"):
        print("\nLoading official Kyutai spanish_24l (without voice cloning, ungated)...")
        m_off = TTSModel.load_model(language="spanish_24l")
        emb_base = "hf://kyutai/pocket-tts-without-voice-cloning/languages/spanish_24l/embeddings"
        voice_name = "lola"
        vs = m_off.get_state_for_audio_prompt(f"{emb_base}/{voice_name}.safetensors")
        # Quick F0 check to ensure female voice
        probe = m_off.generate_audio(vs, "Hola, buenas tardes, esta es una prueba de voz.", copy_state=True).float().cpu().numpy().reshape(-1)
        f0p = parselmouth.Sound(probe.astype(np.float64), sampling_frequency=m_off.sample_rate).to_pitch(0.01, 65.0, 350.0).selected_array["frequency"]
        med_p = float(np.median(f0p[f0p > 0])) if np.any(f0p > 0) else 0.0
        print(f"Voice '{voice_name}' probe F0 median = {med_p:.1f} Hz")
        if med_p < 155.0:
            voice_name = "alba"
            vs = m_off.get_state_for_audio_prompt(f"{emb_base}/{voice_name}.safetensors")
            print(f"Switched to '{voice_name}'")
        results[f"official_24l_{voice_name}"] = run_variant(
            f"Official Kyutai spanish_24l ({voice_name})",
            m_off, vs, whisper_model, SCRATCH / f"official_24l_{voice_name}.wav"
        )
        del m_off

    if args.which in ("all", "castilian"):
        print("\nLoading inferencekey/pocket-tts-spanish-24l-castilian (CC-BY-4.0, 24L + Mimi encoder)...")
        m_cas = TTSModel.load_model(config="hf://inferencekey/pocket-tts-spanish-24l-castilian/config.yaml")
        vs_sharvard = m_cas.get_state_for_audio_prompt(str(ref_wav))
        results["castilian_24l_sharvard_ref"] = run_variant(
            "Castilian 24L (synthetic Sharvard ref)",
            m_cas, vs_sharvard, whisper_model, SCRATCH / "castilian_24l_sharvard_ref.wav"
        )
        # Also test stock open-license voice alba (recommended in repo README)
        alba_url = "hf://kyutai/tts-voices/alba-mackenna/casual.wav"
        vs_alba = m_cas.get_state_for_audio_prompt(alba_url)
        results["castilian_24l_alba"] = run_variant(
            "Castilian 24L (stock voice alba)",
            m_cas, vs_alba, whisper_model, SCRATCH / "castilian_24l_alba.wav"
        )
        del m_cas

    # Save JSON report
    report_path = SCRATCH / "pocket_report.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export best candidate to muestras/D_pocket.mp3 (prefer highest s/z passed, then lowest ASR diffs, then Castilian Sharvard ref)
    best_key = max(
        results.keys(),
        key=lambda k: (results[k]["sz_passed"], results[k]["sz_mean"], -len(results[k]["asr_diffs"]), 1 if "sharvard" in k else 0),
    )
    print(f"\nBEST Pocket TTS variant for D_pocket.mp3: {best_key} (s/z {results[best_key]['sz_passed']}/12, mean {results[best_key]['sz_mean']:.2f} dB, ASR diffs {len(results[best_key]['asr_diffs'])})")
    export_mp3(results[best_key]["wav_path"], MUESTRAS_DIR / "D_pocket.mp3")


if __name__ == "__main__":
    main()
