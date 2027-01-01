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
        pitchShift = 0.0f,
        speedShift = -0.065f,
        livelinessShift = 0.0f,
        gainDb = 0.0f,
        pauseAfterMs = 485,
        warmthDeltaDb = 0.0f,
        presenceDeltaDb = 0.0f,
        endPitchShift = 0.0f,
        ambienceMix = 0.0f
    ),
    CINE_NARRACION(
        displayName = "Cine · Narración",
        pitchShift = -0.005f,
        speedShift = -0.06f,
        livelinessShift = 0.03f,
        gainDb = 0.0f,
        pauseAfterMs = 400,
        warmthDeltaDb = 0.4f,
        presenceDeltaDb = 0.2f,
        endPitchShift = 0.0f,
        ambienceMix = 0.0f
    ),
    AUTORIDAD_ALERTA(
        displayName = "Autoridad · Alerta",
        pitchShift = -0.008f,
        speedShift = 0.0f,
        livelinessShift = -0.03f,
        gainDb = 0.4f,
        pauseAfterMs = 310,
        warmthDeltaDb = 0.0f,
        presenceDeltaDb = 0.8f,
        endPitchShift = 0.0f,
        ambienceMix = 0.0f
    ),
    PREGUNTA_DINAMICA(
        displayName = "Pregunta · Dinámica",
        pitchShift = 0.010f,
        speedShift = 0.01f,
        livelinessShift = 0.04f,
        gainDb = 0.0f,
        pauseAfterMs = 430,
        warmthDeltaDb = 0.0f,
        presenceDeltaDb = 0.3f,
        endPitchShift = 0.042f,
        ambienceMix = 0.0f
    ),
    SERENA_CALMA(
        displayName = "Serena · Calma",
        pitchShift = -0.006f,
        speedShift = -0.08f,
        livelinessShift = -0.03f,
        gainDb = -0.4f,
        pauseAfterMs = 540,
        warmthDeltaDb = 0.5f,
        presenceDeltaDb = -0.5f,
        endPitchShift = 0.0f,
        ambienceMix = 0.0f
    ),
    PROFESIONAL_CLARA(
        displayName = "Profesional · Clara",
        pitchShift = 0.0f,
        speedShift = 0.0f,
        livelinessShift = 0.0f,
        gainDb = 0.0f,
        pauseAfterMs = 290,
        warmthDeltaDb = 0.0f,
        presenceDeltaDb = 0.2f,
        endPitchShift = 0.0f,
        ambienceMix = 0.0f
    )
}

/**
 * Classifies Castilian Spanish utterances into situational expressive prosody profiles
 * and locates salient focus words inside each phrase for natural melodic life.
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

    private val STOPWORDS = setOf(
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en",
        "con", "sin", "por", "para", "que", "y", "e", "o", "u", "a", "al", "su",
        "sus", "mi", "mis", "tu", "tus", "se", "lo", "le", "les", "me", "te", "nos",
        "es", "son", "era", "eran", "fue", "más", "muy", "pero", "sino", "como",
        "sobre", "entre", "bajo", "hasta", "desde", "durante", "hacia", "ante",
        "toda", "todo", "todos", "todas", "aquella", "aquel", "este", "esta"
    )

    data class PhraseProsody(
        val focusPositions: List<Float> = emptyList(),
        val commaPositions: List<Float> = emptyList(),
        val isYesNoQuestion: Boolean = false,
        val isWhQuestion: Boolean = false,
        val isExclamation: Boolean = false,
        val isDialogue: Boolean = false
    )

    private val WH_PREFIXES = listOf(
        "qué ", "que ", "cómo ", "como ", "dónde ", "donde ", "cuándo ", "cuando ",
        "quién ", "quien ", "quiénes ", "quienes ", "cuánto ", "cuánta ", "cuántos ", "cuántas ",
        "cuál ", "cuáles ", "por qué ", "para qué ", "a qué ", "de qué ", "en qué ", "con quién ",
        "a quién ", "a dónde ", "adónde ", "desde cuándo ", "hasta cuándo "
    )

    private val WORD_REGEX = Regex("[\\p{L}]+")

    /**
     * Analyses intra-phrase prosodic markers: focus words, enumeration commas,
     * yes/no vs wh-questions, exclamations, and dialogue.
     */
    fun analyzePhrase(text: String): PhraseProsody {
        val trimmed = text.trim()
        val isQ = trimmed.contains('¿') || trimmed.contains('?')
        var isWh = false
        var isYn = false
        if (isQ) {
            val qIdx = trimmed.indexOf('¿')
            val afterQ = (if (qIdx >= 0) trimmed.substring(qIdx + 1) else trimmed)
                .trimStart()
                .lowercase(Locale("es", "ES"))
            isWh = WH_PREFIXES.any { afterQ.startsWith(it) }
            isYn = !isWh
        }
        val isEx = trimmed.contains('¡') || trimmed.contains('!')
        val isDlg = trimmed.contains('—') || trimmed.contains('"') || trimmed.contains('«') || trimmed.contains('»')

        val n = trimmed.length.coerceAtLeast(1)
        val commas = ArrayList<Float>()
        for (i in trimmed.indices) {
            if (trimmed[i] == ',' || trimmed[i] == ';') {
                val pos = i.toFloat() / n
                if (pos in 0.10f..0.88f) commas.add(pos)
            }
        }
        return PhraseProsody(
            focusPositions = findFocusPositions(trimmed),
            commaPositions = commas,
            isYesNoQuestion = isYn,
            isWhQuestion = isWh,
            isExclamation = isEx,
            isDialogue = isDlg
        )
    }

    /**
     * Locates 1–2 salient content words inside [text] (relative positions in `[0.15, 0.80]`)
     * so intonation comes alive within the phrase without changing speaker identity.
     */
    fun findFocusPositions(text: String): List<Float> {
        val n = text.length.coerceAtLeast(1)
        val candidates = ArrayList<Pair<Float, Float>>() // (salience, position)
        for (m in WORD_REGEX.findAll(text)) {
            val word = m.value.lowercase(Locale("es", "ES"))
            if (word in STOPWORDS || word.length < 4) continue
            val pos = ((m.range.first + m.range.last + 1) * 0.5f) / n
            if (pos in 0.15f..0.80f) {
                val salience = word.length - 1.2f * kotlin.math.abs(pos - 0.52f)
                candidates.add(salience to pos)
            }
        }
        if (candidates.isEmpty()) {
            return if (text.length >= 18) listOf(0.48f) else emptyList()
        }
        candidates.sortByDescending { it.first }
        val chosen = ArrayList<Float>(2)
        for ((_, pos) in candidates) {
            if (chosen.all { kotlin.math.abs(pos - it) >= 0.30f }) {
                chosen.add(pos)
                if (chosen.size >= 2) break
            }
        }
        chosen.sort()
        return chosen
    }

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
