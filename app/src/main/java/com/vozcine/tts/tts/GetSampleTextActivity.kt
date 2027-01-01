package com.vozcine.tts.tts

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.speech.tts.TextToSpeech

/**
 * Returns a cinematic Castilian Spanish sample sentence for Samsung TTS preview.
 */
class GetSampleTextActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val result = Intent().apply {
            putExtra(
                TextToSpeech.Engine.EXTRA_SAMPLE_TEXT,
                "Hola. Soy Valeria, tu voz de cine sin conexión. ¿Preparado para escuchar con claridad, cercanía y autoridad?"
            )
        }
        setResult(TextToSpeech.LANG_AVAILABLE, result)
        finish()
    }
}
