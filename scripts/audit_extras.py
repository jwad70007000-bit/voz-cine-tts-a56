#!/usr/bin/env python3
"""Auditoría empírica de extranjerismos, siglas, números, fechas y nombres propios con ONNX + Whisper small."""

import json
import sys
from pathlib import Path

import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_valeria_viva import (
    ASSETS,
    PRONUNCIATION_OVERRIDES,
    SCRATCH,
    SR,
    load_lexicon,
    load_whisper,
    make_plan,
    master_viva,
    phonemize_text,
    synth_raw,
    transcribe_wav,
)

# 16 frases ya normalizadas (exactamente lo que SpanishTextNormalizer.kt produce)
AUDIT_SENTENCES = [
    ("extranj_apps", "Le envié el enlace por WhatsApp y lo busqué en Google y YouTube."),
    ("extranj_media", "Escucho un podcast de tecnología en Spotify y veo series en Netflix."),
    ("extranj_tech", "Conecta el iPhone o Android por Bluetooth a la red wifi para hacer streaming."),
    ("extranj_work", "El equipo de marketing envió el email con el informe de software y hardware."),
    ("extranj_web", "La startup lanzó una app en la cloud con buen feedback y mejor ranking."),
    ("extranj_ocio", "Fui al parking y al camping antes de escuchar jazz y rock en el show."),
    ("extranj_food", "Pedimos un sandwich, una pizza, un croissant y café gourmet con el chef."),
    ("extranj_cine", "El thriller fue un bestseller, pero el trailer incluía un spoiler y un flashback."),
    ("propios_1", "El profesor Hawkins leyó a Shakespeare en Cambridge y Oxford."),
    ("propios_2", "Viajamos a Nueva York, Washington y Hollywood el pasado verano."),
    ("propios_3", "Einstein y Turing cambiaron la historia, igual que Samsung, Nintendo y PlayStation."),
    ("propios_marcas", "Compararon coches de Volkswagen, Mercedes, Porsche y Peugeot."),
    ("siglas", "Trae el de ene i, el pe de efe, la u erre ele y el u ese be con cuatro ka y cinco ge."),
    ("numeros_dias", "Solo queda un día, aunque pasaron veintiún días y doscientos días."),
    ("fechas_horas", "El quince de marzo de dos mil veintisiete a las catorce y treinta, a menos cinco grados."),
    ("unidades_mult", "Escuchar a uno coma cinco por o dos por con un tope de ciento cuarenta hercios y veinticinco por ciento."),
]


def main():
    cfg = json.loads((ASSETS / "voz.json").read_text(encoding="utf-8"))
    id_map = cfg["phoneme_id_map"]
    lex = load_lexicon()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ASSETS / "voz.onnx"), opts, providers=["CPUExecutionProvider"])
    wmodel = load_whisper("small")

    out = []
    print("=== AUDITORÍA EMPÍRICA: EXTRANJERISMOS, NOMBRES PROPIOS, SIGLAS, NÚMEROS Y FECHAS ===", flush=True)
    for tag, sent in AUDIT_SENTENCES:
        pl = make_plan("viva", sent, ext_rate=1.0, contour_expand=0.25, noise_scale=0.45, noise_w=0.35)
        ph = phonemize_text(sent, lex, PRONUNCIATION_OVERRIDES)
        raw = synth_raw(sess, ph, id_map, pl)
        wav = master_viva(raw, SR, pl)
        hyp = transcribe_wav(wmodel, wav, SR, beam_size=5)
        print(f"  [{tag:14s}] REF: {sent}", flush=True)
        print(f"                   HYP: {hyp}", flush=True)
        out.append({"tag": tag, "ref": sent, "hyp": hyp, "ipa": ph})

    SCRATCH.mkdir(parents=True, exist_ok=True)
    (SCRATCH / "audit_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
