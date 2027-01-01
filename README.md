# Voz Cine TTS v3.1 · Voz Deleite (castellano de España, sin conexión)

Motor de texto a voz para Android (Samsung Galaxy A56, ARM64). Mujer, castellano peninsular, afinado para escuchar libros durante horas con auriculares sin fatiga.

## Qué cambia en la v3.1 (modo **Deleite** por defecto)
- **Pausas vivas y párrafos reales:** conserva los saltos de línea (`\n`), divide frases largas en pausas respiratorias y ajusta cada silencio según puntuación, longitud y una pequeña variación humana.
- **Mejor toma de tres:** genera 3 tomas por frase y se queda con la más limpia y estable (mayor periodicidad/HNR, menos temblor y menos clics).
- **Declinación natural de párrafo:** el tono baja suavemente a lo largo del párrafo y vuelve a subir al empezar el siguiente, posando los finales de frase.
- **Acabado aterciopelado y seco:** sin ambiente de sala para maximizar la limpieza (`HNR`), suavizado sutil en `3,1 kHz` y control de graves en `380 Hz`, sin tocar la banda `4–10 kHz` que distingue `/s/` de `/θ/`.
- **Muestras en `muestras/`:** `A_equilibrada.mp3`, `B_calida_grave.mp3` y `C_mas_viva.mp3`.

## Base de la v3.0
- **Voz:** locutora española real (Piper `es_ES-sharvard-medium`, corpus Sharvard, `es_ES`, `sid = 1`), que distingue *casa/caza* en 12 de 12 pares. Sin Kokoro ni mezclas de voces.
- **Pronunciación:** diccionario de ~60.000 palabras, enlace entre palabras y lectura corregida de miles, decimales, euros, fechas, horas, teléfonos, romanos y siglas.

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
