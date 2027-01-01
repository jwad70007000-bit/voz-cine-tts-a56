package com.vozcine.tts.engine

import java.util.Locale

/**
 * Cómo cambia la voz en cada situación, siempre dentro de la misma locutora.
 * Los valores son desvíos pequeños: dos frases seguidas no deben sonar a personas distintas.
 */
enum class Situation(
    val displayName: String,
    val pitchShift: Float,
    val speedShift: Float,
    val livelinessShift: Float,
    val gainDb: Float,
    val pauseAfterMs: Int
) {
    CINE_NARRACION("Cine · Narración", -0.015f, -0.07f, 0.06f, 0f, 380),
    AUTORIDAD_ALERTA("Autoridad · Alerta", -0.030f, 0.01f, -0.06f, 1.5f, 300),
    PREGUNTA_DINAMICA("Pregunta · Dinámica", 0.030f, 0.02f, 0.12f, 0f, 420),
    SERENA_CALMA("Serena · Calma", -0.025f, -0.13f, -0.08f, -2f, 520),
    PROFESIONAL_CLARA("Profesional · Clara", 0f, 0f, 0f, 0f, 280)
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

    fun analyze(sentence: String, mode: VoiceMode): Situation {
        return when (mode) {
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
            trimmed.contains('—')
        ) {
            return Situation.CINE_NARRACION
        }

        return Situation.PROFESIONAL_CLARA
    }
}
