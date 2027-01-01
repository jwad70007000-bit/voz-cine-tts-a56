package com.vozcine.tts.engine

/** Ajustes de la voz que el usuario mueve en la app. */
data class VoiceProfile(
    val mode: VoiceMode = VoiceMode.DELEITE,
    val maturity: Float = 0.30f,        // 0 = tono original, 1 = 5 % más grave (nunca voz masculina)
    val authority: Float = 0.55f,       // firmeza: menos vaivén y más presencia
    val cinemaSmooth: Float = 0.80f,    // suavizado sutil aterciopelado (tope -1 dB en 3,15 kHz)
    val expressiveness: Float = 0.85f,  // expresividad dentro de la frase (expansión de curva 25–45 %)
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
    val focusPitchLift: Float = 0.088f,
    val focusBoostDb: Float = 2.2f,
    val minTailF0Hz: Float = 145f,
    // Nuevos parámetros Valeria Viva (WSOLA + TD-PSOLA)
    val timeStretchRate: Float = 1.0f,
    val contourExpand: Float = 0.35f,
    val commaPositions: List<Float> = emptyList(),
    val commaPitchLift: Float = 0.064f,
    val isYesNoQuestion: Boolean = false,
    val isWhQuestion: Boolean = false,
    val isExclamation: Boolean = false,
    val isDialogue: Boolean = false,
    val microRhythmDepth: Float = 0.071f,
    val wordEnergyDepthDb: Float = 1.2f
) {
    companion object {
        fun of(
            profile: VoiceProfile,
            situation: Situation,
            externalRate: Float = 1f,
            sentenceIndexInParagraph: Int = 0,
            sentencesInParagraph: Int = 1,
            focusPositions: List<Float> = emptyList(),
            phraseProsody: SituationalProsodyAnalyzer.PhraseProsody? = null
        ): RenderPlan {
            val x = profile.expressiveness.coerceIn(0f, 1.5f)
            val auth = profile.authority.coerceIn(0f, 1f)
            val smooth = profile.cinemaSmooth.coerceIn(0f, 1f)
            val mat = profile.maturity.coerceIn(0f, 1f)

            // Tope estricto: la bajada de tono respecto a la voz original nunca supera el 5 %
            val basePitch = (1.00f - 0.05f * mat).coerceIn(0.95f, 1.02f)

            // Diferencia entre situaciones acotada a ±1 % (máximo 2 % total) en TODOS los modos
            val sitPitchShift = situation.pitchShift.coerceIn(-0.010f, 0.010f)

            val pp = phraseProsody
            val effFocus = pp?.focusPositions ?: focusPositions
            val isQ = situation == Situation.PREGUNTA_DINAMICA || pp?.isYesNoQuestion == true || pp?.isWhQuestion == true
            val isEx = situation == Situation.AUTORIDAD_ALERTA || pp?.isExclamation == true
            val isYnQ = pp?.isYesNoQuestion ?: (situation == Situation.PREGUNTA_DINAMICA)
            val isWhQ = pp?.isWhQuestion ?: false
            val isDlg = pp?.isDialogue ?: false
            val commas = pp?.commaPositions ?: emptyList()

            // Expansión de curva F0 dentro de [0.25, 0.45] en el rango habitual de expresividad
            val contourExpand = (0.20f + 0.18f * x).coerceIn(0.15f, 0.45f)

            // Velocidad de articulación SIEMPRE natural en el motor neuronal (nunca acelerar lengthScale)
            val natArticulationRate = 0.92f * (if (isQ) 1.01f else 1.0f)
            // Cualquier cambio de velocidad pedido por el usuario/lector se aplica después con WSOLA
            val requestedSpeed = (profile.speedFactor * externalRate).coerceIn(0.5f, 3.0f)
            val timeStretchRate = if (profile.mode == VoiceMode.DELEITE) {
                (requestedSpeed / 0.95f).coerceIn(0.5f, 3.0f)
            } else {
                ((requestedSpeed / 0.95f) * (1f + situation.speedShift.coerceIn(-0.08f, 0.05f))).coerceIn(0.5f, 3.0f)
            }

            if (profile.mode == VoiceMode.DELEITE) {
                // Declinación muy suave (±0,6 %): evita saltos entre frases seguidas
                val decl = if (sentencesInParagraph > 1) {
                    val frac = sentenceIndexInParagraph.coerceIn(0, sentencesInParagraph - 1).toFloat() /
                        (sentencesInParagraph - 1)
                    0.012f * (0.5f - frac)
                } else 0f

                val sitPitch = when {
                    isQ -> 0.010f
                    isEx -> 0.005f
                    else -> 0f
                }
                val pitch = (basePitch * (1f + decl + sitPitch)).coerceIn(0.95f, 1.04f)
                val velvet = -(1.0f * smooth).coerceIn(0f, 1.0f) // tope estricto -1,0 dB
                return RenderPlan(
                    lengthScale = (pitch / natArticulationRate).coerceIn(0.98f, 1.15f),
                    noiseScale = (0.45f - 0.02f * (auth - 0.5f)).coerceIn(0.38f, 0.52f),
                    noiseW = (0.35f + 0.03f * (0.5f - auth)).coerceIn(0.28f, 0.44f),
                    pitch = pitch,
                    warmthDb = (1.4f + 0.75f * smooth).coerceIn(0f, 3.0f),
                    presenceDb = if (isEx) 0.4f else 0.1f,
                    gainDb = if (isEx) 0.4f else 0f,
                    endPitchShift = 0f, // gestionado por TD-PSOLA con subida real de pregunta
                    ambienceMix = 0f,   // sin eco en ningún modo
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
                    focusPositions = effFocus,
                    focusPitchLift = (0.060f + 0.080f * contourExpand).coerceIn(0.050f, 0.110f),
                    focusBoostDb = (1.6f + 1.8f * contourExpand).coerceIn(1.5f, 2.6f),
                    minTailF0Hz = 145f,
                    timeStretchRate = timeStretchRate,
                    contourExpand = contourExpand,
                    commaPositions = commas,
                    commaPitchLift = (0.045f + 0.055f * contourExpand).coerceIn(0.040f, 0.080f),
                    isYesNoQuestion = isYnQ,
                    isWhQuestion = isWhQ,
                    isExclamation = isEx,
                    isDialogue = isDlg,
                    microRhythmDepth = (0.05f + 0.06f * contourExpand).coerceIn(0.04f, 0.09f),
                    wordEnergyDepthDb = (0.9f + 0.9f * contourExpand).coerceIn(0.7f, 1.5f)
                )
            }

            val pitch = (basePitch * (1f + sitPitchShift)).coerceIn(0.95f, 1.04f)
            return RenderPlan(
                lengthScale = (pitch / natArticulationRate).coerceIn(0.98f, 1.15f),
                noiseScale = (0.45f + situation.livelinessShift.coerceIn(-0.04f, 0.04f) - 0.03f * (auth - 0.5f)).coerceIn(0.38f, 0.52f),
                noiseW = (0.35f + situation.livelinessShift.coerceIn(-0.04f, 0.04f) - 0.03f * (auth - 0.5f)).coerceIn(0.28f, 0.44f),
                pitch = pitch,
                warmthDb = (1.4f + 0.9f * smooth + situation.warmthDeltaDb.coerceIn(-0.5f, 0.8f)).coerceIn(0f, 3.5f),
                presenceDb = (1.0f * auth + situation.presenceDeltaDb.coerceIn(-1.0f, 1.2f)).coerceIn(-1.0f, 2.5f),
                gainDb = situation.gainDb.coerceIn(-0.6f, 0.6f),
                endPitchShift = 0f,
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
                focusPositions = effFocus,
                focusPitchLift = (0.055f + 0.075f * contourExpand).coerceIn(0.045f, 0.105f),
                focusBoostDb = (1.5f + 1.6f * contourExpand).coerceIn(1.4f, 2.5f),
                minTailF0Hz = 145f,
                timeStretchRate = timeStretchRate,
                contourExpand = contourExpand,
                commaPositions = commas,
                commaPitchLift = (0.040f + 0.050f * contourExpand).coerceIn(0.035f, 0.075f),
                isYesNoQuestion = isYnQ,
                isWhQuestion = isWhQ,
                isExclamation = isEx,
                isDialogue = isDlg,
                microRhythmDepth = (0.045f + 0.055f * contourExpand).coerceIn(0.035f, 0.085f),
                wordEnergyDepthDb = (0.8f + 0.8f * contourExpand).coerceIn(0.6f, 1.4f)
            )
        }
    }
}
