package com.vozcine.tts.engine

/** Ajustes de la voz que el usuario mueve en la app. */
data class VoiceProfile(
    val mode: VoiceMode = VoiceMode.AUTO,
    val maturity: Float = 0.50f,        // 0 = tono original de la locutora, 1 = más grave y madura
    val authority: Float = 0.55f,       // firmeza: menos vaivén y más presencia
    val cinemaSmooth: Float = 0.55f,    // calidez de sala de cine
    val expressiveness: Float = 0.85f,  // cuánto cambia la voz según la situación
    val speedFactor: Float = 0.98f
)

enum class VoiceMode(val id: String, val label: String) {
    AUTO("auto", "Automático"),
    CINE("cine", "Cine / Narración"),
    AUTORIDAD("autoridad", "Autoridad"),
    CERCANA("cercana", "Cercana"),
    ALERTA("alerta", "Alerta"),
    SERENA("serena", "Serena")
}

/** Valores finales con los que se genera una frase. */
data class RenderPlan(
    val lengthScale: Float,
    val noiseScale: Float,
    val noiseW: Float,
    val pitch: Float,
    val warmthDb: Float,
    val presenceDb: Float,
    val gainDb: Float,
    val endPitchShift: Float = 0f,
    val ambienceMix: Float = 0f
) {
    companion object {
        fun of(profile: VoiceProfile, situation: Situation, externalRate: Float = 1f): RenderPlan {
            val x = profile.expressiveness.coerceIn(0f, 1.5f)
            val auth = profile.authority.coerceIn(0f, 1f)
            val smooth = profile.cinemaSmooth.coerceIn(0f, 1f)
            val pitch = ((1f - 0.16f * profile.maturity.coerceIn(0f, 1f)) * (1f + situation.pitchShift * x))
                .coerceIn(0.78f, 1.06f)
            val speed = (profile.speedFactor * (1f + situation.speedShift * x) * externalRate).coerceIn(0.5f, 3f)
            return RenderPlan(
                // Bajar el tono alarga el audio; se compensa aquí para no cambiar la velocidad
                lengthScale = pitch / speed,
                noiseScale = (0.60f + situation.livelinessShift * x - 0.08f * (auth - 0.5f)).coerceIn(0.38f, 0.82f),
                noiseW = (0.75f + situation.livelinessShift * x - 0.20f * (auth - 0.5f)).coerceIn(0.45f, 0.95f),
                pitch = pitch,
                warmthDb = (5f * smooth + situation.warmthDeltaDb * x).coerceIn(0f, 6.5f),
                presenceDb = (3f * auth + situation.presenceDeltaDb * x).coerceIn(-2.0f, 4.5f),
                gainDb = situation.gainDb * x,
                endPitchShift = (situation.endPitchShift * x).coerceIn(-0.05f, 0.075f),
                ambienceMix = (situation.ambienceMix * smooth * (0.5f + 0.5f * x)).coerceIn(0f, 1.0f)
            )
        }
    }
}
