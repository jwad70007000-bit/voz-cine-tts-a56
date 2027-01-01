package com.vozcine.tts.engine

/** Ajustes de la voz que el usuario mueve en la app. */
data class VoiceProfile(
    val mode: VoiceMode = VoiceMode.DELEITE,
    val maturity: Float = 0.90f,        // 0 = tono original, 1 = 5 % más grave (nunca voz masculina)
    val authority: Float = 0.55f,       // firmeza: menos vaivén y más presencia
    val cinemaSmooth: Float = 0.90f,    // suavizado sutil aterciopelado (tope -1 dB en 3,15 kHz)
    val expressiveness: Float = 0.85f,  // expresividad dentro de la frase (diferencia entre situaciones <= 2 %)
    val speedFactor: Float = 0.95f
)

enum class VoiceMode(val id: String, val label: String) {
    DELEITE("deleite", "Deleite"),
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
    val ambienceMix: Float = 0f,
    val velvetCutDb: Float = 0f,
    val mudCutDb: Float = -2.4f,
    val highPassHz: Float = 90f,
    val warmthHz: Float = 180f,
    val warmthQ: Float = 1.1f,
    val mudHz: Float = 400f,
    val mudQ: Float = 1.0f,
    val velvetHz: Float = 3150f,
    val velvetQ: Float = 1.0f,
    val padMs: Int = 60,
    val takes: Int = 1,
    val targetDbfs: Float = -19.0f,
    val focusPositions: List<Float> = emptyList(),
    val focusPitchLift: Float = 0.042f,
    val focusBoostDb: Float = 1.6f,
    val minTailF0Hz: Float = 149f
) {
    companion object {
        fun of(
            profile: VoiceProfile,
            situation: Situation,
            externalRate: Float = 1f,
            sentenceIndexInParagraph: Int = 0,
            sentencesInParagraph: Int = 1,
            focusPositions: List<Float> = emptyList()
        ): RenderPlan {
            val x = profile.expressiveness.coerceIn(0f, 1.5f)
            val auth = profile.authority.coerceIn(0f, 1f)
            val smooth = profile.cinemaSmooth.coerceIn(0f, 1f)
            val mat = profile.maturity.coerceIn(0f, 1f)

            // Tope estricto: la bajada de tono respecto a la voz original nunca supera el 5 %
            val basePitch = (1.00f - 0.05f * mat).coerceIn(0.95f, 1.02f)

            // Diferencia entre situaciones acotada a ±1 % (máximo 2 % total) en TODOS los modos
            val sitPitchShift = situation.pitchShift.coerceIn(-0.010f, 0.010f)

            if (profile.mode == VoiceMode.DELEITE) {
                // Declinación muy suave (±0,6 %): evita saltos entre frases seguidas
                val decl = if (sentencesInParagraph > 1) {
                    val frac = sentenceIndexInParagraph.coerceIn(0, sentencesInParagraph - 1).toFloat() /
                        (sentencesInParagraph - 1)
                    0.012f * (0.5f - frac)
                } else 0f

                val isQ = situation == Situation.PREGUNTA_DINAMICA
                val isEx = situation == Situation.AUTORIDAD_ALERTA
                val sitPitch = when {
                    isQ -> 0.010f
                    isEx -> -0.008f
                    else -> 0f
                }
                val pitch = (basePitch * (1f + decl + sitPitch)).coerceIn(0.95f, 1.04f)
                val sitSpeed = if (isQ) 1.01f else 1.00f
                // profile.speedFactor 0.95 * 0.932 ≈ 0.885 (articulación serena sin comerse sílabas)
                val speed = (profile.speedFactor * 0.932f * sitSpeed * externalRate).coerceIn(0.5f, 3f)
                val velvet = -(1.0f * smooth).coerceIn(0f, 1.0f) // tope estricto -1,0 dB
                return RenderPlan(
                    lengthScale = pitch / speed,
                    noiseScale = (0.58f - 0.02f * (auth - 0.5f)).coerceIn(0.45f, 0.65f),
                    noiseW = (0.48f + 0.04f * (0.5f - auth)).coerceIn(0.45f, 0.60f),
                    pitch = pitch,
                    warmthDb = (1.5f + 0.8f * smooth).coerceIn(0f, 3.0f),
                    presenceDb = if (isEx) 0.3f else 0f,
                    gainDb = if (isEx) 0.4f else 0f,
                    endPitchShift = if (isQ) 0.042f else 0f,
                    ambienceMix = 0f, // sin eco en ningún modo
                    velvetCutDb = velvet,
                    mudCutDb = -2.4f,
                    highPassHz = 90f,
                    warmthHz = 180f,
                    warmthQ = 1.1f,
                    mudHz = 400f,
                    mudQ = 1.0f,
                    velvetHz = 3150f,
                    velvetQ = 1.0f,
                    padMs = 60,
                    takes = 4,
                    targetDbfs = -19.0f,
                    focusPositions = focusPositions,
                    focusPitchLift = (0.042f * (0.6f + 0.4f * x)).coerceIn(0.015f, 0.055f),
                    focusBoostDb = (1.6f * (0.6f + 0.4f * x)).coerceIn(0.5f, 2.2f),
                    minTailF0Hz = 149f
                )
            }

            val pitch = (basePitch * (1f + sitPitchShift)).coerceIn(0.95f, 1.04f)
            val speed = (profile.speedFactor * (1f + situation.speedShift.coerceIn(-0.08f, 0.05f)) * externalRate).coerceIn(0.5f, 3f)
            val isQ = situation == Situation.PREGUNTA_DINAMICA
            return RenderPlan(
                lengthScale = pitch / speed,
                noiseScale = (0.58f + situation.livelinessShift.coerceIn(-0.06f, 0.06f) - 0.04f * (auth - 0.5f)).coerceIn(0.45f, 0.65f),
                noiseW = (0.50f + situation.livelinessShift.coerceIn(-0.05f, 0.05f) - 0.04f * (auth - 0.5f)).coerceIn(0.45f, 0.60f),
                pitch = pitch,
                warmthDb = (1.6f + 1.0f * smooth + situation.warmthDeltaDb.coerceIn(-0.5f, 0.8f)).coerceIn(0f, 3.5f),
                presenceDb = (1.2f * auth + situation.presenceDeltaDb.coerceIn(-1.0f, 1.2f)).coerceIn(-1.0f, 2.5f),
                gainDb = situation.gainDb.coerceIn(-0.6f, 0.6f),
                endPitchShift = if (isQ) 0.042f else 0f,
                ambienceMix = 0f, // sin eco en ningún modo
                velvetCutDb = -(0.9f * smooth).coerceIn(0f, 1.0f),
                mudCutDb = -2.4f,
                highPassHz = 90f,
                warmthHz = 180f,
                warmthQ = 1.1f,
                mudHz = 400f,
                mudQ = 1.0f,
                velvetHz = 3150f,
                velvetQ = 1.0f,
                padMs = 60,
                takes = 1,
                targetDbfs = -19.0f,
                focusPositions = focusPositions,
                focusPitchLift = (0.036f * (0.6f + 0.4f * x)).coerceIn(0.015f, 0.050f),
                focusBoostDb = (1.4f * (0.6f + 0.4f * x)).coerceIn(0.5f, 2.0f),
                minTailF0Hz = 149f
            )
        }
    }
}
