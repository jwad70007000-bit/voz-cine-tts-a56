package com.vozcine.tts.engine

import java.util.Locale

enum class Situation(val displayName: String, val delta: VoiceBlendDelta, val speedMultiplier: Float) {
    CINE_NARRACION(
        displayName = "Cine · Narración",
        delta = VoiceBlendDelta(isabella = 0.08f, nicole = 0.06f, alex = 0.02f),
        speedMultiplier = 0.93f
    ),
    AUTORIDAD_ALERTA(
        displayName = "Autoridad · Alerta",
        delta = VoiceBlendDelta(kore = 0.08f, emma = 0.05f, alex = 0.03f),
        speedMultiplier = 1.03f
    ),
    PREGUNTA_DINAMICA(
        displayName = "Pregunta · Dinámica",
        delta = VoiceBlendDelta(emma = 0.04f, isabella = 0.02f),
        speedMultiplier = 1.01f
    ),
    SERENA_CALMA(
        displayName = "Serena · Calma",
        delta = VoiceBlendDelta(nicole = 0.08f, isabella = 0.06f),
        speedMultiplier = 0.89f
    ),
    PROFESIONAL_CLARA(
        displayName = "Profesional · Clara",
        delta = VoiceBlendDelta(emma = 0.04f, isabella = 0.02f),
        speedMultiplier = 1.00f
    )
}

/**
 * Classifies Castilian Spanish utterances into situational expressive prosody profiles.
 */
object SituationalProsodyAnalyzer {

    private val URGENT_KEYWORDS = listOf(
        "atención", "alerta", "urgente", "cuidado", "emergencia",
        "peligro", "aviso", "importante", "error", "precaución",
        "inmediat", "advertencia", "batería baja", "alto"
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
