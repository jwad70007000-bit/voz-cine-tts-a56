package com.vozcine.tts.engine

/** Ajustes de la voz que el usuario mueve en la app. */
data class VoiceProfile(
    val mode: VoiceMode = VoiceMode.DELEITE,
    val maturity: Float = 0.50f,        // 0 = tono original de la locutora, 1 = más grave y madura
    val authority: Float = 0.55f,       // firmeza: menos vaivén y más presencia
    val cinemaSmooth: Float = 0.55f,    // calidez aterciopelada
    val expressiveness: Float = 0.85f,  // cuánto cambia la voz según la situación
    val speedFactor: Float = 0.98f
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
    val mudCutDb: Float = 0f,
    val highPassHz: Float = 70f,
    val warmthHz: Float = 205f,
    val takes: Int = 1,
    val targetDbfs: Float = -19.0f
) {
    companion object {
        fun of(
            profile: VoiceProfile,
            situation: Situation,
            externalRate: Float = 1f,
            sentenceIndexInParagraph: Int = 0,
            sentencesInParagraph: Int = 1
        ): RenderPlan {
            val x = profile.expressiveness.coerceIn(0f, 1.5f)
            val auth = profile.authority.coerceIn(0f, 1f)
            val smooth = profile.cinemaSmooth.coerceIn(0f, 1f)
            val mat = profile.maturity.coerceIn(0f, 1f)

            if (profile.mode == VoiceMode.DELEITE) {
                // Declinación natural de tono a lo largo del párrafo; vuelve a subir en el siguiente
                val decl = if (sentencesInParagraph > 1) {
                    val frac = sentenceIndexInParagraph.coerceIn(0, sentencesInParagraph - 1).toFloat() /
                        (sentencesInParagraph - 1)
                    0.048f * (0.5f - frac)
                } else 0f

                val isQ = situation == Situation.PREGUNTA_DINAMICA
                val isEx = situation == Situation.AUTORIDAD_ALERTA
                val sitPitch = when {
                    isQ -> 0.026f * x
                    isEx -> -0.020f * x
                    else -> 0f
                }
                val basePitch = 0.975f - 0.16f * mat // maturity 0.50 -> 0.895
                val pitch = (basePitch * (1f + decl + sitPitch)).coerceIn(0.78f, 1.06f)
                val sitSpeed = when {
                    isQ -> 1.02f
                    isEx -> 1.01f
                    else -> 1.00f
                }
                val speed = (profile.speedFactor * 0.934f * sitSpeed * externalRate).coerceIn(0.5f, 3f) // 0.98*0.934 ≈ 0.915
                return RenderPlan(
                    lengthScale = pitch / speed,
                    noiseScale = (0.56f + (if (isQ) 0.03f else 0f) * x - 0.04f * (auth - 0.5f)).coerceIn(0.38f, 0.78f),
                    noiseW = (0.78f + (if (isQ) 0.06f else if (isEx) -0.04f else 0f) * x).coerceIn(0.45f, 0.95f),
                    pitch = pitch,
                    warmthDb = (2.1f + 3.1f * smooth).coerceIn(0f, 6.5f),
                    presenceDb = (if (isEx) 0.4f else 0f),
                    gainDb = if (isEx) 0.4f * x else 0f,
                    endPitchShift = (if (isQ) 0.052f else if (isEx) -0.025f else -0.022f) * x,
                    ambienceMix = 0f, // seco y limpio para máxima HNR y cero fatiga
                    velvetCutDb = -(1.4f + 2.2f * smooth), // smooth 0.55 -> -2.6 dB @ 3.1 kHz
                    mudCutDb = -0.7f,
                    highPassHz = 85f,
                    warmthHz = 190f,
                    takes = 3,
                    targetDbfs = -19.5f
                )
            }

            val pitch = ((1f - 0.16f * mat) * (1f + situation.pitchShift * x))
                .coerceIn(0.78f, 1.06f)
            val speed = (profile.speedFactor * (1f + situation.speedShift * x) * externalRate).coerceIn(0.5f, 3f)
            return RenderPlan(
                lengthScale = pitch / speed,
                noiseScale = (0.60f + situation.livelinessShift * x - 0.08f * (auth - 0.5f)).coerceIn(0.38f, 0.82f),
                noiseW = (0.75f + situation.livelinessShift * x - 0.20f * (auth - 0.5f)).coerceIn(0.45f, 0.95f),
                pitch = pitch,
                warmthDb = (5f * smooth + situation.warmthDeltaDb * x).coerceIn(0f, 6.5f),
                presenceDb = (3f * auth + situation.presenceDeltaDb * x).coerceIn(-2.0f, 4.5f),
                gainDb = situation.gainDb * x,
                endPitchShift = (situation.endPitchShift * x).coerceIn(-0.05f, 0.075f),
                ambienceMix = (situation.ambienceMix * smooth * (0.5f + 0.5f * x)).coerceIn(0f, 1.0f),
                velvetCutDb = 0f,
                mudCutDb = 0f,
                highPassHz = 70f,
                warmthHz = 205f,
                takes = 1,
                targetDbfs = -19.0f
            )
        }
    }
}
