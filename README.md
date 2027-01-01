# Voz Cine TTS v2.0 — Valeria Cine (Castellano de España `es-ES` · 100% Offline)

Motor oficial de **Texto a Voz (TTS) para Android** diseñado para **Samsung Galaxy A56** con **auténtico acento castellano peninsular (`es-ES`) y distinción real `c`/`z` (`/θ/`) frente a `s` (`/s/`)**, impulsado por **Kokoro-82M v1.0 ONNX (24 kHz)** y un fonemizador IPA determinista para español de España.

## Qué cambia en v2.0 (solución definitiva al acento castellano)
- **Sustituye Supertonic-3 por Kokoro-82M v1.0 (`ef_dora` + mezclas de cine y autoridad)**, entrenado con fonemas IPA de `espeak-ng -v es`.
- **Fonemizador castellano determinista (`CastilianPhonemizer.kt`):**
  - `c` antes de `e/i` y `z` → **`/θ/`** (*cine, voz, decisión, corazón, gracias, ciudad, zapato, catorce*)
  - `s` → **`/s/`** (distinción peninsular real, sin seseo)
  - `j`/`ge`/`gi` → `/x/`, `ch` → `/ʧ/`, `ñ` → `/ɲ/`, `ll` → `/ʎ/`, `rr` → `/r/`, `r` → `/ɾ/`
  - Acentuación prosódica exacta según reglas RAE.
- **Números en castellano completos (`SpanishTextNormalizer.kt`):** cardinales (`0–999.999.999`), horas (`14:30`), decimales, euros (`€`), porcentajes (`%`) y abreviaturas (`Sr.`, `Sra.`, `Dr.`, `km/h`, `etc.`).
- **Voz Valeria Cine (~40 años, agradable, con autoridad y dinámica):** mezcla anclada siempre en `ef_dora` (`≥ 62%`) con matices suaves de `bf_isabella`, `bf_emma`, `af_kore`, `af_nicole` y un toque sutil de `em_alex` (`≤ 8%`).
- **Más ligero y rápido:** APK de ~110 MB (ARM64 `arm64-v8a`, 100% offline).

## Instalación en Samsung Galaxy A56
> **Importante:** si tenías instalada la **v1.0**, **desinstálala primero** antes de instalar la **v2.0** (cada compilación en GitHub Actions usa una clave de firma distinta).

1. Descarga `VozCineTTS-A56-v2.0-Castellano.apk` desde **Releases → v2.0.0**.
2. Ábrelo e instálalo.
3. Abre **Voz Cine TTS** y pulsa **Abrir Ajustes de Texto a Voz** (*Ajustes → Administración general → Texto a voz → Motor preferido*).
4. Elige **Voz Cine TTS · Valeria (Castellano es-ES)**.

## Compilar desde código fuente
```bash
python3 scripts/fetch_assets.py
gradle --no-daemon testDebugUnitTest assembleRelease
```

## Licencias de terceros
- **Kokoro-82M v1.0 ONNX:** Apache-2.0 (`hexgrad/Kokoro-82M` · `onnx-community/Kokoro-82M-v1.0-ONNX`).
- **ONNX Runtime Android:** Microsoft (MIT).
