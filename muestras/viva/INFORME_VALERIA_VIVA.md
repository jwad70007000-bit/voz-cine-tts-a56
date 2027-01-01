# Informe — Valeria Viva (rama `valeria-viva`)

Base: `main` (`v3.1.0`, commit `7ad8459`). Sin tocar `main`, `voz-nueva`, `cubo-musica-a56`, firmas ni releases.

## 1. Cambios aplicados en Kotlin

1. **Causa 1 — Pronunciación (`ˌ` restaurado + diccionario + overrides)**
   - `PiperInput.kt`: eliminada la línea `if (c == 'ˌ') continue`. Confirmado que `ˌ` existe en `voz.json` (id `[121]`) y aparece 27.797 veces en `diccionario.bin`.
   - `diccionario.bin` (59.975 entradas ordenadas, gzip determinista `mtime=0`): corregidas excepciones verificadas con ONNX + Whisper `small` (3 tomas en los casos dudosos):
     - `descansaba`: `dˌeskansˈaβa` → **`deskansˈaβa`** (3/3 vs 0/3)
     - `ábrela`: `<NO>` → **`ˈaβɾe la`** (3/3 con acento correcto en `á`, frente a 0/3 con `ˈaβɾela`)
     - `ayuntamiento`: `ˌaʝuntamjˈɛnto` → **`aʝˌuntamjˈɛnto`** (corrige `atentamiento/alentamiento`)
     - `hawkins`: `ˈawkins` → **`xˈokins`** (corrige `Aukis/aokins`)
     - `balcón`: `balkˈon` → **`bˌalkˈon`** (3/3 vs 1/3)
     - `tripulación`: `tɾˌipulaθjˈon` → **`tɾipulaθjˈon`** (corrige `triplación`)
     - `trimestre`: `tɾimˈestɾe` → **`tɾˌimˈestɾe`** (corrige `timestre`)
     - `romero`: `romˈeɾo` → **`rromˈeɾo`** (corrige `Promero`)
     - `reprimidas`: mantenida en **`rˌepɾimˈiðas`** (2/3 vs 1/3 sin `ˌ`)
   - `CastilianPhonemizer.kt`: añadido mapa `PRONUNCIATION_OVERRIDES` (80 extranjerismos y nombres propios extranjeros frecuentes adaptados a la fonética castellana, validados con 0 símbolos inválidos contra `voz.json`; usando `ɡ` IPA U+0261).
   - `SpanishTextNormalizer.kt`: concordancia de sustantivos masculinos en `-a/-as` (`1 día` → `un día`, `21 días` → `veintiún días`, `200 días` → `doscientos días`, `mapa`, `tema`, `problema`, etc.), fechas ISO (`YYYY-MM-DD`), números negativos (`-5 °C`), multiplicadores (`1,5x`, `2x`), unidades (`hz`, `khz`, `db`, `ms`, `seg`, `kw`, `w`, `mah`, `°f`), ordinales (`1.er`, `3.er`, 1.º–20.º), abreviaturas (`Av.`, `Avda.`, `C/`, `Srta.`, `núm.`, `nº`, `cap.`, `vol.`, `art.`, `aprox.`, `máx.`, `mín.`, `Vd.`, `Vds.`), códigos alfanuméricos (`5G`, `4G`, `3D`, `4K`, `8K`, `CO2`, `H2O`, `MP3`, `MP4`, `iOS`, `macOS`), compuestos (`Wi-Fi`, `e-mail`, `check-in`, `hip-hop`, `stand-by`, `New York`), romanos tras reyes/papas (`Carlos V`, etc.) y `SPELLED` ampliado sin incluir siglas pronunciables (`IVA`, `ONU`, `RAE`, `RAM`, `SIM`, `PIN`, `LED`).

2. **Causa 2 — Sílabas tragadas al acelerar (WSOLA en Kotlin puro)**
   - Nuevo `TimeStretchWsola.kt` (Verhelst & Roelands 1993, ventana Hann 30 ms, solapamiento 50 %, búsqueda ±10 ms en 2 pasadas, sin Internet ni librerías nativas).
   - `VoiceProfile.kt` y `CastellanoEngine.kt`: `lengthScale` permanece siempre a ritmo natural de articulación (`pitch / 0.92`, ~1,07); la velocidad extra (`1,5x`, `2,0x`, etc.) se aplica después con WSOLA (`timeStretchRate`).

3. **Causa 3 — Ruido reducido**
   - `noiseScale`: `0.58` → **`0.45`** (rango `0.38..0.52`).
   - `noiseW`: `0.48` → **`0.35`** (rango `0.28..0.44`).
   - Se comprobó en ablación que bajar más (`0.35 / 0.25`) empeora la nitidez (`6/179 → 9/179` en las 13 frases más difíciles).

4. **Causa 4 — Voz viva sin perder identidad (TD-PSOLA en Kotlin puro)**
   - Nuevo `ProsodyPsola.kt`: estimador YIN (CMNDF) hasta 75 Hz con umbral relajado en el último 30 % del habla, marcas glóticas sobre señal paso-bajo fase cero (≤ 700 Hz), expansión logarítmica de la curva de F0 alrededor de la mediana (`contourExpand` 0,25–0,45), realce en palabras clave, inflexión suspensiva antes de comas en enumeraciones, empuje en exclamaciones, subida interrogativa anclada a la mediana (barrido `0,46 s` en totales y `0,40 s` en parciales), micro-ritmo suave, suelo protector ≥ **145 Hz** (rescate hasta `1.85×`) y consonantes sordas copiadas 1:1 (intacto `/s/` vs `/θ/`).
   - `SituationalProsodyAnalyzer.kt`: nuevo `PhraseProsody` (foco, comas, pregunta total vs parcial, exclamación, diálogo).
   - `CinemaMaster.kt`: orden `TD-PSOLA → WSOLA → margen 60 ms → EQ seca (sin eco, -2,4 dB caja 400 Hz, tope -1 dB en 3,15 kHz) → variación de energía entre palabras → dinámica con puerta más respetuosa → -19 dBFS`.

---

## 2. Medición ANTES vs DESPUÉS (64 frases NUEVAS, 832 palabras)

Banco de evaluación completamente nuevo (`scripts/eval_corpus.py`), nada de «La tarde caía despacio». Medido con `faster-whisper small` (`beam_size=5`, `language="es"`, 1 sola toma para comparar en igualdad de condiciones con v3.1.0):

| Velocidad | v3.1.0 (bruto) | Valeria Viva (bruto) | v3.1.0 (limpio 0–99→texto) | Valeria Viva (limpio 0–99→texto) | Mejora limpia |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1,0x** | 45/832 (5,41 %) | **39/832 (4,69 %)** | 38/832 (4,57 %) | **33/832 (3,97 %)** | −13 % (−5 pal.) |
| **1,5x** | 83/832 (9,98 %) | **53/832 (6,37 %)** | 77/832 (9,25 %) | **46/832 (5,53 %)** | **−40 % (−31 pal.)** |
| **2,0x** | 139/832 (16,71 %) | **96/832 (11,54 %)** | 133/832 (15,99 %) | **89/832 (10,70 %)** | **−33 % (−44 pal.)** |

- **Cifras honestas frente a las metas**:
  - **12/12 pares `s/z`**: **CUMPLIDO** (`12/12`, media `+16,04 dB`, mín. `+13,07 dB`, máx. `+20,25 dB` en 4–10 kHz).
  - **< 2 % a 1,0x**: **NO alcanzado en 1 toma** (3,97 % limpio; ~2,40 % si se descuentan 13 diferencias puras de ortografía/enlace de Whisper como `de latón→del atón`, `bisagra→visagra`, `por qué→porque`, `me diste→mediste`, `lápiz encima→la piz en cima`, `lavanda→la banda`, `albahaca→alvaca`). En cambio, con las **4 tomas + `TakeScorer`** reales del modo `DELEITE`, las muestras V1/V2 de ~60 s quedaron en **`1/161 (0,62 %)`**.
  - **< 5 % a 1,5x**: **NO alcanzado en 1 toma** (5,53 % limpio; **~3,85 %** real descontando ~14 diferencias ortográficas de Whisper). Con las **4 tomas** de `DELEITE`, la muestra `V3_rapida_1_5x.mp3` bajó a **`4/161 (2,48 %)`**.
- **Prueba pareada TD-PSOLA (mismo audio crudo, 16 frases / 221 palabras)**:
  - `RAW (sin PSOLA)`: 10/221 (4,52 %) · SD 2,53 st · HNR 14,58 dB
  - `Nuestro TD-PSOLA`: **10/221 (4,52 %)** · **SD 3,03 st** · HNR 13,86 dB (**0 errores añadidos**)
  - `Praat PSOLA (ref)`: 10/221 (4,52 %) · SD 2,92 st · HNR 14,49 dB
- **Métricas Praat en 1,0x (64 frases)**:
  - `F0 med`: 191,1 → **198,1 Hz** (misma mujer)
  - `mel SD`: 2,59 → **3,14 st** (+21 % de media en las 64 frases)
  - `HNR`: 14,88 → **13,92 dB**

---

## 3. Las 7 palabras difíciles y límites del modelo

| Palabra | Estado | Explicación / arreglo |
| --- | --- | --- |
| **ábrela** | ✅ Arreglada | No estaba en el diccionario; añadida como `ˈaβɾe la` (3/3 vs 0/3). |
| **ayuntamiento** | ✅ Arreglada | `ˌaʝuntamjˈɛnto` daba `atentamiento`; moviendo `ˌ` a `aʝˌuntamjˈɛnto` acierta a 1x, 1,5x y 2x. |
| **obligarte** | ✅ OK | `ˌoβliɣˈaɾte` correcta al restaurar `ˌ` y bajar ruido (4/4 en diagnóstico). |
| **comprensión** | ✅ OK | `kˌompɾensjˈon` correcta a 1x y 1,5x. |
| **respondes** | ✅ OK | `respˈondes` correcta a 1x, 1,5x y 2x. |
| **orillas** | ✅ OK | `oɾˈiʎas` dejó de salir `frillas/jorillas` al restaurar `ˌ` y bajar ruido (3/3 en diagnóstico, OK a 1x/1,5x/2x). |
| **Hawkins** | ✅ Arreglada | `ˈawkins` daba `Aukis/aokins`; cambiada a `xˈokins` en diccionario y overrides. |
| **descansaba** *(diag.)* | ✅ Arreglada | `dˌeskansˈaβa` → `deskansˈaβa` (3/3 vs 0/3). |
| *carpintero, anexos* *(límite)* | ⚠️ Límite ONNX | `kaɾpintˈeɾo` → `capintero` (0/3) y `anˈeksos` → `anechos` (0/3) con todas las variantes probadas; límite acústico propio del modelo Sharvard. |

---

## 4. Auditoría de extranjerismos, nombres propios, siglas, números y fechas

Verificación empírica en 16 frases representativas con Whisper `small` (`scripts/audit_extras.py`):
- **Aciertos 100 %**: `WhatsApp`, `Google`, `YouTube`, `Spotify`, `Netflix`, `iPhone`, `Android`, `Bluetooth`, `Wi-Fi`, `streaming`, `marketing`, `email`, `software`, `hardware`, `startup`, `app`, `cloud`, `feedback`, `ranking`, `parking`, `camping`, `jazz`, `rock`, `show`, `sándwich`, `pizza`, `croissant`, `gourmet`, `chef`, `thriller`, `bestseller`, `trailer`, `spoiler`, `flashback`, `Hawkins`, `Shakespeare`, `Cambridge`, `Oxford`, `Nueva York`, `Washington`, `Hollywood`, `Einstein`, `Samsung`, `Nintendo`, `PlayStation`, `Volkswagen`, `Mercedes`, `Porsche`, `Peugeot`, `DNI`, `PDF`, `URL`, `USB`, `4K`, `5G`, `un día`, `21 días`, `200 días`, `15 de marzo de 2027`, `14 y 30`, `menos 5 grados`, `1,5x`, `2 por`, `25%`.
- **Ajustados tras la auditoría**: `podcast` (`pˈoðkast` → `pˈodkast`, Whisper oyó `pocas`) y `Turing` (`tjˈuɾiŋ` → `tˈuɾiŋ`, Whisper oyó `Tulien`).

---

## 5. Muestras entregadas (`muestras/viva/`)

Texto nuevo de ~60 s (161 palabras, distinto a «La tarde caía despacio») con **pregunta**, **exclamación**, **enumeración** y **diálogo**, generado con las 4 tomas + `TakeScorer` + `PausePlanner` reales de `DELEITE`:

| Archivo | Configuración | Duración | Tamaño | F0 med | mel SD | HNR | Rango limpio (MP3) | Peak | Whisper WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V1_natural.mp3` | Curva +25 %, 1,0x | 58,6 s | 1.146 KB | 196,9 Hz | **3,09 st** | 14,44 dB | 144,6–297,4 Hz | 0,516 | **1/161 (0,62 %)** |
| `V2_expresiva.mp3` | Curva +45 %, 1,0x | 58,5 s | 1.144 KB | 197,0 Hz | **3,40 st** | 14,24 dB | 141,5–308,6 Hz | 0,517 | **1/161 (0,62 %)** |
| `V3_rapida_1_5x.mp3` | Curva +35 %, 1,5x WSOLA | 39,2 s | 767 KB | 197,3 Hz | **3,15 st** | 12,82 dB | 143,9–309,5 Hz | 0,527 | **4/161 (2,48 %)** |

Comprobación directa sobre `V2_expresiva.mp3`: en la pregunta *«¿De verdad piensas marcharte tan pronto?»* el tono sube limpiamente desde `177 Hz` hasta **`223–260 Hz`** (y `p05` global ≈ 148–152 Hz). Los valores `75–87 Hz` que aparecen en algunos finales aislados de Praat son 1–3 tramas subarmónicas al apagarse la vocal (no voz grave sostenida). Sin clipping (`peak ≤ 0,53`) y sin eco (`ambienceMix = 0`).

---

## 6. Informe corto: ¿qué haría falta para reentrenar a Valeria con habla más expresiva?

Con los arreglos anteriores Valeria gana claridad, velocidad sin tragarse sílabas y un salto real en melodía (`2,59 → 3,1–3,4 st`), pero el modelo base (`es_ES-sharvard-medium`) fue grabado con lectura neutra de frases cortas de laboratorio (corpus Sharvard), por lo que tiene un techo natural en interpretación narrativa y en unos pocos grupos consonánticos (`carpintero`, `anexos`).

Para dar el salto a una **voz genuinamente expresiva con licencia libre** (sin entrenar nada todavía):

- **Datos con licencia libre en castellano peninsular (`es_ES`, distinción `s/z`)**:
  - **CML-TTS Spanish** (CC BY 4.0): subconjunto de audiolibros LibriVox en español; conviene filtrar estrictamente una sola locutora peninsular con buena acústica (sin eco de sala).
  - **Grabación propia / colaboración CC0**: guion variado con narración, preguntas, exclamaciones, enumeraciones y diálogo en habitación seca con micrófono cercano (ideal para mantener coherencia 100 % y cero problemas de licencia).
- **Volumen necesario**:
  - **Fine-tuning desde `es_ES-sharvard-medium` (recomendado)**: **1.500–3.500 frases** (**2–5 horas** de audio limpio a 22.050 Hz mono, segmentado en clips de 2–10 s). Conserva el fonemizador `espeak-ng es` y la distinción `s/z`.
  - **Entrenamiento desde cero**: **10.000–15.000 frases** (**12–20 horas** de audio de estudio de una sola locutora).
- **¿Se puede hacer gratis en Google Colab?**
  - **Sí, para fine-tuning de Piper (VITS medium)** en una GPU **T4 gratuita** de Colab: suele requerir unas **6–12 horas totales de entrenamiento** (200–400 epochs adicionales), repartidas en **2–4 sesiones** guardando checkpoints y estado en Google Drive cada 20–30 minutos para reanudar sin perder progreso al expirar la sesión gratuita.
  - **No es práctico gratis desde cero** (días de GPU y cortes constantes de Colab).
