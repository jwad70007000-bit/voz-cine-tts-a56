# Voz Cine TTS — Valeria (Samsung Galaxy A56 · 100% Offline)

Motor oficial de **Texto a Voz (TTS) para Android** con **Valeria Cine**, una voz femenina madura (~40 años), agradable, con autoridad y presencia de cine, impulsada por **Supertonic-3 (int8 ONNX · 44,1 kHz)** y vectores de estilo **Supertonic VoiceLab**.

## Características principales
- **100% offline y privado:** todos los modelos neuronales van incluidos en el APK. Sin internet, sin cuentas y sin suscripciones.
- **Motor del sistema Android:** funciona en cualquier app del Samsung Galaxy A56 que use Texto a Voz (lectores de libros, accesibilidad, navegadores, notas, etc.).
- **Estilo dinámico según la situación (modo Automático):** detecta cada frase y ajusta expresividad, suavidad, graves y velocidad:
  - *Cine · Narración* (frases largas, literarias o con puntos suspensivos)
  - *Autoridad · Alerta* (exclamaciones o palabras de aviso/urgencia)
  - *Pregunta · Dinámica* (entonación melódica)
  - *Serena · Calma* (tono suave y reposado)
  - *Profesional · Clara* (mensajes cortos y notificaciones)
- **Laboratorio de Voz en directo:** sliders en tiempo real para edad/madurez, autoridad/graves, suavidad/cine, expresividad, melodía, velocidad y calidad (pasos de difusión 5–10).
- **Exportación WAV (44,1 kHz):** guarda cualquier locución directamente en `Descargas/VozCineTTS/`.

## Instalación en Samsung Galaxy A56
1. Descarga `VozCineTTS-A56-v1.0.apk` desde la sección **Releases** de este repositorio.
2. Ábrelo e instálalo (acepta permitir instalaciones de fuentes desconocidas para tu navegador o Gestor de archivos si Android lo solicita).
3. Abre **Voz Cine TTS** una vez y pulsa **Abrir Ajustes de Texto a Voz** (o ve manualmente a: **Ajustes → Administración general → Texto a voz → Motor preferido**).
4. Selecciona **Voz Cine TTS · Valeria (Offline es-ES)**.

> **Nota sobre el acento:** Supertonic-3 utiliza un modelo neuronal `<es>` unificado de altísima naturalidad (44,1 kHz). En la mayoría de frases suena claro y natural para España, aunque en alguna palabra con `c`/`z` puede inclinarse ligeramente hacia español neutro.

## Compilar desde código fuente
Los modelos `.onnx` y el keystore de firma no se suben a Git. Para recompilar localmente:
```bash
python3 scripts/fetch_assets.py
python3 scripts/prepare_voices.py
gradle testDebugUnitTest assembleRelease
```

## Licencias de terceros
- **Supertonic-3:** Supertone Inc. (OpenRAIL-M).
- **Supertonic VoiceLab:** `franciscocarloserra/supertonic-voicelab` (MIT code / OpenRAIL-M voice derivatives).
- **ONNX Runtime Android:** Microsoft (MIT).
