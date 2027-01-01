#!/usr/bin/env python3
"""Diagnostica variantes IPA para palabras difíciles y fallos recurrentes con ONNX + Whisper small."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_valeria_viva import (
    ASSETS,
    SR,
    load_lexicon,
    load_whisper,
    master_viva,
    make_plan,
    phonemize_text,
    synth_raw,
    transcribe_wav,
    norm_word,
)

# (palabra, frase_de_prueba, [lista de variantes IPA a comparar])
TESTS = [
    ("descansaba", "Sobre el escritorio descansaba un mapa antiguo.", [
        "dˌeskansˈaβa", "deskansˈaβa", "dˌeskansˈaba",
    ]),
    ("ábrela", "Si encuentras la caja azul, ábrela con cuidado.", [
        "ˈaβɾela", "ˈabɾela",
    ]),
    ("ayuntamiento", "Mañana acudiremos al ayuntamiento para entregar el documento.", [
        "ˌaʝuntamjˈɛnto", "ˌaʝuntamjˈento", "aʝuntamjˈento", "aʝˌuntamjˈɛnto", "ˌaʎuntamjˈɛnto",
    ]),
    ("obligarte", "No pueden obligarte a firmar el contrato sin leerlo.", [
        "ˌoβliɣˈaɾte", "oβliɣˈaɾte", "obliɣˈaɾte", "ˌobliɣˈaɾte",
    ]),
    ("comprensión", "Gracias por tu comprensión durante esta semana complicada.", [
        "kˌompɾensjˈon", "kompɾensjˈon",
    ]),
    ("respondes", "Cuando te escribo, ¿por qué nunca respondes al mensaje?", [
        "respˈondes", "rˌespˈondes",
    ]),
    ("orillas", "Las olas golpeaban las orillas rocosas cerca del faro.", [
        "oɾˈiʎas", "oɾˈiʝas", "oɾˈijas",
    ]),
    ("hawkins", "El investigador Hawkins anotó las tres variables en su cuaderno.", [
        "ˈawkins", "xˈokins", "xˈɔkins" if False else "xˈokins", "xˈowkins", "xˈakins",
    ]),
    ("reprimidas", "Sus palabras reprimidas durante meses brotaron al fin.", [
        "rˌepɾimˈiðas", "repɾimˈiðas",
    ]),
    ("tripulación", "En medio del océano, la tripulación vigilaba el horizonte.", [
        "tɾˌipulaθjˈon", "tɾipulaθjˈon",
    ]),
    ("anexos", "Hacen falta gráficos, conclusiones claras, anexos y fuentes.", [
        "anˈeksos", "anˈesos", "anˈeɣsos",
    ]),
    ("aromática", "Nunca había probado una mermelada de higos tan aromática.", [
        "ˌaɾomˈatika", "aɾomˈatika",
    ]),
    ("linterna", "La mochila debe llevar agua, linterna, silbato y botiquín.", [
        "lintˈɛɾna", "lintˈeɾna",
    ]),
    ("albahaca", "En el jardín crecen lavanda, romero, tomillo y albahaca.", [
        "ˌalβaˈaka", "alβaˈaka", "alβˈaka",
    ]),
    ("romero", "En el jardín crecen lavanda, romero y tomillo.", [
        "romˈeɾo", "rromˈeɾo",
    ]),
    ("librería", "Recuerdas el nombre de aquella librería pequeña.", [
        "lˌiβɾeɾˈia", "liβɾeɾˈia",
    ]),
    ("trimestre", "Podemos revisar las cuentas del trimestre después.", [
        "tɾimˈestɾe", "tɾˌimˈestɾe",
    ]),
    ("rapidez", "Los pilares son sencillez, precisión, rapidez y ahorro.", [
        "rˌapiðˈeθ", "rapiðˈeθ",
    ]),
    ("refugio", "Las gaviotas buscaban refugio cerca del faro.", [
        "refˈuxjo", "rˌefˈuxjo",
    ]),
]


def main():
    cfg = json.loads((ASSETS / "voz.json").read_text(encoding="utf-8"))
    id_map = cfg["phoneme_id_map"]
    lex = load_lexicon()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ASSETS / "voz.onnx"), opts, providers=["CPUExecutionProvider"])
    wmodel = load_whisper("small")

    print("=== DIAGNÓSTICO DE PALABRAS DIFÍCILES (con ˌ, noise 0.45/0.35, sin PSOLA/WSOLA) ===", flush=True)
    for word, sent, variants in TESTS:
        target_norm = norm_word(word)
        print(f"\n[{word}] (diccionario: {lex.get(word, '<NO>')}) | «{sent}»", flush=True)
        for v in variants:
            ov = {word: v}
            ph = phonemize_text(sent, lex, ov)
            plan = make_plan("viva", sent, ext_rate=1.0, contour_expand=0.35, use_psola=False, noise_scale=0.45, noise_w=0.35)
            raw = synth_raw(sess, ph, id_map, plan)
            wav = master_viva(raw, SR, plan)
            hyp = transcribe_wav(wmodel, wav, SR, beam_size=5)
            ok = target_norm in [norm_word(t) for t in hyp.split()]
            mark = "OK  " if ok else "MISS"
            print(f"  {mark} {v:18s} -> {hyp}", flush=True)


if __name__ == "__main__":
    main()
