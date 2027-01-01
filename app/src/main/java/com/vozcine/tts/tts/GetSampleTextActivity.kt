package com.vozcine.tts.tts

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.speech.tts.TextToSpeech

/**
 * Returns a Peninsular Castilian Spanish sample sentence showcasing c/z distinción.
 */
class GetSampleTextActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val result = Intent().apply {
            putExtra(
                TextToSpeech.Engine.EXTRA_SAMPLE_TEXT,
                "Hola. Soy Valeria, tu voz de cine en castellano de España. ¿Preparado para escuchar con claridad, cercanía y decisión?"
            )
        }
        setResult(TextToSpeech.LANG_AVAILABLE, result)
        finish()
    }
}
