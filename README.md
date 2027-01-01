# Voz Cine TTS v3.0 · castellano de España, sin conexión

Motor de texto a voz para Android (Samsung Galaxy A56, ARM64). Mujer, castellano peninsular.

## Qué cambia en la v3.0
- **Voz nueva.** La v2.0 (Kokoro `ef_dora`) recibía bien la «z», pero la pronunciaba como «s»: al medir el audio, la diferencia entre *casa* y *caza* era de 0-1 dB. La locutora actual (corpus Sharvard, `es_ES`) las distingue en 12 de 12 pares, con unos 10 dB. Además, la v2.0 mezclaba hasta un 38 % de otras voces, casi todas inglesas y americanas.
- **Pronunciación.** Diccionario de unas 60.000 palabras, reglas para el resto y enlace natural entre palabras.
- **Lectura.** Miles, decimales, euros, fechas, horas, teléfonos, números romanos y siglas.
- **Acabado.** Tono ajustable, calidez, presencia y volumen parejo.

## Instalar
Desinstala la versión anterior (cada compilación se firma con una clave distinta), instala el APK y elige *Voz Cine TTS* en Ajustes → Administración general → Texto a voz.

## Compilar
```bash
python3 scripts/fetch_assets.py
gradle --no-daemon testDebugUnitTest assembleRelease
```

## Licencias
- Voz: Piper `es_ES-sharvard-medium`, corpus Sharvard (CC BY 3.0, Universidad de Edimburgo), afinada a partir de la voz *lessac*. Revisa las condiciones de *lessac* antes de cualquier uso comercial.
- Lista de palabras: `wordfreq` (datos CC BY-SA 4.0). Pronunciación de referencia generada con espeak-ng.
- ONNX Runtime: MIT.
