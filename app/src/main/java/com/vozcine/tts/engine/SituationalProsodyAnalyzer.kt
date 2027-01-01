package com.vozcine.tts.engine

import java.util.Locale

enum class Situation(val displayName: String, val delta: StyleDelta, val speedMultiplier: Float) {
    CINE_NARRACION(
        displayName = "Cine · Narración",
        delta = StyleDelta(deep = 0.4f, silky = 0.8f, shrill = -0.3f, arousal = 0.15f),
        speedMultiplier = 0.95f
    ),
    AUTORIDAD_ALERTA(
        displayName = "Autoridad · Alerta",
        delta = StyleDelta(deep = 0.55f, arousal = 0.7f, silky = -0.2f),
        speedMultiplier = 1.04f
    ),
    PREGUNTA_DINAMICA(
        displayName = "Pregunta · Dinámica",
        delta = StyleDelta(singsong = 1.0f, arousal = 0.45f, silky = 0.3f),
        speedMultiplier = 1.02f
    ),
    SERENA_CALMA(
        displayName = "Serena · Calma",
        delta = StyleDelta(silky = 1.2f, arousal = -0.6f, deep = 0.2f),
        speedMultiplier = 0.93f
    ),
    PROFESIONAL_CLARA(
        displayName = "Profesional · Clara",
        delta = StyleDelta(deep = 0.2f, silky = 0.4f, arousal = 0.2f),
        speedMultiplier = 1.02f
    )
}

/**
 * Classifies Spanish utterances into situational expressive prosody profiles.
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

        // 1. Urgent / authoritative alerts & exclamations
        if (trimmed.contains('¡') || trimmed.contains('!') ||
            URGENT_KEYWORDS.any { lower.contains(it) }
        ) {
            return Situation.AUTORIDAD_ALERTA
        }

        // 2. Questions -> dynamic, melodic intonation
        if (trimmed.contains('¿') || trimmed.contains('?')) {
            return Situation.PREGUNTA_DINAMICA
        }

        // 3. Calm / evening / relaxation cues
        if (CALM_KEYWORDS.any { lower.contains(it) }) {
            return Situation.SERENA_CALMA
        }

        // 4. Long / cinematic narrative sentences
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

        // 5. Short / notification default
        return Situation.PROFESIONAL_CLARA
    }
}
