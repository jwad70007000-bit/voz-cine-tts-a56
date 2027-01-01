package com.vozcine.tts.engine

import java.util.Locale

/**
 * Cómo cambia la voz en cada situación, siempre dentro de la misma locutora (~40 años,
 * tono agradable, con autoridad y presencia de cine).
 * Los desvíos están calibrados para sonar expresivos sin parecer nunca otra persona.
 */
enum class Situation(
    val displayName: String,
    val pitchShift: Float,
    val speedShift: Float,
    val livelinessShift: Float,
    val gainDb: Float,
    val pauseAfterMs: Int,
    val warmthDeltaDb: Float,
    val presenceDeltaDb: Float,
    val endPitchShift: Float,
    val ambienceMix: Float
) {
    DELEITE_LECTURA(
        displayName = "Deleite · Lectura larga",
        pitchShift = -0.025f,
        speedShift = -0.065f,
        livelinessShift = 0.04f,
        gainDb = 0.0f,
        pauseAfterMs = 485,
        warmthDeltaDb = 1.0f,
        presenceDeltaDb = 0.0f,
        endPitchShift = -0.022f,
        ambienceMix = 0.0f
    ),
    CINE_NARRACION(
        displayName = "Cine · Narración",
        pitchShift = -0.015f,
        speedShift = -0.07f,
        livelinessShift = 0.08f,
        gainDb = 0.0f,
        pauseAfterMs = 400,
        warmthDeltaDb = 1.4f,
        presenceDeltaDb = 0.3f,
        endPitchShift = -0.020f,
        ambienceMix = 1.0f
    ),
    AUTORIDAD_ALERTA(
        displayName = "Autoridad · Alerta",
        pitchShift = -0.028f,
        speedShift = 0.01f,
        livelinessShift = -0.06f,
        gainDb = 1.5f,
        pauseAfterMs = 310,
        warmthDeltaDb = 0.4f,
        presenceDeltaDb = 1.8f,
        endPitchShift = -0.025f,
        ambienceMix = 0.35f
    ),
    PREGUNTA_DINAMICA(
        displayName = "Pregunta · Dinámica",
        pitchShift = 0.025f,
        speedShift = 0.02f,
        livelinessShift = 0.12f,
        gainDb = 0.0f,
        pauseAfterMs = 430,
        warmthDeltaDb = 0.0f,
        presenceDeltaDb = 0.6f,
        endPitchShift = 0.052f,
        ambienceMix = 0.50f
    ),
    SERENA_CALMA(
        displayName = "Serena · Calma",
        pitchShift = -0.022f,
        speedShift = -0.12f,
        livelinessShift = -0.08f,
        gainDb = -2.0f,
        pauseAfterMs = 540,
        warmthDeltaDb = 1.8f,
        presenceDeltaDb = -1.4f,
        endPitchShift = -0.030f,
        ambienceMix = 0.90f
    ),
    PROFESIONAL_CLARA(
        displayName = "Profesional · Clara",
        pitchShift = 0.0f,
        speedShift = 0.0f,
        livelinessShift = 0.0f,
        gainDb = 0.0f,
        pauseAfterMs = 290,
        warmthDeltaDb = 0.0f,
        presenceDeltaDb = 0.4f,
        endPitchShift = -0.010f,
        ambienceMix = 0.25f
    )
}

/**
 * Classifies Castilian Spanish utterances into situational expressive prosody profiles.
 */
object SituationalProsodyAnalyzer {

    private val URGENT_KEYWORDS = listOf(
        "atención", "alerta", "urgente", "cuidado", "emergencia",
        "peligro", "aviso", "importante", "error", "precaución",
        "inmediat", "advertencia", "batería baja"
    )

    private val CALM_KEYWORDS = listOf(
        "calma", "silencio", "descansa", "buenas noches", "respira",
        "tranquil", "suave", "sueño", "duerme", "seren", "pausa", "reláj"
    )

    private val CINEMA_KEYWORDS = listOf(
        "madrugada", "destino", "historia", "recuerda", "escucha",
        "imagina", "jamás", "nunca olvides", "noche"
    )

    fun analyze(sentence: String, mode: VoiceMode): Situation {
        return when (mode) {
            VoiceMode.DELEITE -> {
                val trimmed = sentence.trim()
                when {
                    trimmed.contains('¿') || trimmed.contains('?') -> Situation.PREGUNTA_DINAMICA
                    trimmed.contains('¡') || trimmed.contains('!') -> Situation.AUTORIDAD_ALERTA
                    else -> Situation.DELEITE_LECTURA
                }
            }
            VoiceMode.CINE -> Situation.CINE_NARRACION
            VoiceMode.AUTORIDAD -> Situation.AUTORIDAD_ALERTA
            VoiceMode.CERCANA -> Situation.PREGUNTA_DINAMICA
            VoiceMode.ALERTA -> Situation.AUTORIDAD_ALERTA
            VoiceMode.SERENA -> Situation.SERENA_CALMA
            VoiceMode.AUTO -> detectSituation(sentence)
        }
    }

    fun detectSituation(sentence: String): Situation {
        val trimmed = sentence.trim()
        val lower = trimmed.lowercase(Locale("es", "ES"))

        if (trimmed.contains('¡') || trimmed.contains('!') ||
            URGENT_KEYWORDS.any { lower.contains(it) }
        ) {
            return Situation.AUTORIDAD_ALERTA
        }

        if (trimmed.contains('¿') || trimmed.contains('?')) {
            return Situation.PREGUNTA_DINAMICA
        }

        if (CALM_KEYWORDS.any { lower.contains(it) }) {
            return Situation.SERENA_CALMA
        }

        if (trimmed.length >= 85 ||
            trimmed.contains("...") ||
            trimmed.contains('…') ||
            trimmed.contains('«') ||
            trimmed.contains('"') ||
            trimmed.contains(';') ||
            trimmed.contains(':') ||
            trimmed.contains('—') ||
            CINEMA_KEYWORDS.any { lower.contains(it) }
        ) {
            return Situation.CINE_NARRACION
        }

        return Situation.PROFESIONAL_CLARA
    }
}
