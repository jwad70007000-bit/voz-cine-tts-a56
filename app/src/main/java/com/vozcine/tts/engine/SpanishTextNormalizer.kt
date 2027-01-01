package com.vozcine.tts.engine

/**
 * Castilian Spanish (es-ES) text normalizer with full cardinal number-to-words conversion,
 * times, decimals, euro currency, percentages, abbreviations, and sentence chunking.
 */
object SpanishTextNormalizer {

    private val EMOJI_AND_CONTROL_REGEX = Regex(
        "[\\x{1F600}-\\x{1F64F}" +
            "\\x{1F300}-\\x{1F5FF}" +
            "\\x{1F680}-\\x{1F6FF}" +
            "\\x{1F700}-\\x{1F77F}" +
            "\\x{1F780}-\\x{1F7FF}" +
            "\\x{1F800}-\\x{1F8FF}" +
            "\\x{1F900}-\\x{1F9FF}" +
            "\\x{1FA00}-\\x{1FA6F}" +
            "\\x{1FA70}-\\x{1FAFF}" +
            "\\x{2600}-\\x{26FF}" +
            "\\x{2700}-\\x{27BF}" +
            "\\x{1F1E6}-\\x{1F1FF}]"
    )

    private val TIME_REGEX = Regex("\\b([01]?\\d|2[0-3]):([0-5]\\d)\\b")
    private val EURO_AFTER_REGEX = Regex("(\\d+(?:[.,]\\d{1,2})?)\\s*€")
    private val EURO_BEFORE_REGEX = Regex("€\\s*(\\d+(?:[.,]\\d{1,2})?)")
    private val PERCENT_REGEX = Regex("(\\d+(?:[.,]\\d+)?)\\s*%")
    private val DECIMAL_REGEX = Regex("\\b(\\d+),(\\d+)\\b")
    private val INTEGER_REGEX = Regex("\\b\\d{1,9}\\b")
    private val SENTENCE_SPLIT_REGEX = Regex("(?<=[.!?…;])\\s+")

    private val ABBREVIATION_RULES = listOf(
        Regex("\\bSra\\.", RegexOption.IGNORE_CASE) to "Señora",
        Regex("\\bSr\\.", RegexOption.IGNORE_CASE) to "Señor",
        Regex("\\bDra\\.", RegexOption.IGNORE_CASE) to "Doctora",
        Regex("\\bDr\\.", RegexOption.IGNORE_CASE) to "Doctor",
        Regex("\\bDña\\.", RegexOption.IGNORE_CASE) to "Doña",
        Regex("\\bkm/h\\b", RegexOption.IGNORE_CASE) to "kilómetros por hora",
        Regex("\\betc\\.", RegexOption.IGNORE_CASE) to "etcétera",
        Regex("\\bp\\.\\s*ej\\.", RegexOption.IGNORE_CASE) to "por ejemplo",
        Regex("\\bn\\.º\\s*", RegexOption.IGNORE_CASE) to "número ",
        Regex("\\bUd\\.", RegexOption.IGNORE_CASE) to "usted",
        Regex("\\bUds\\.", RegexOption.IGNORE_CASE) to "ustedes",
        Regex("\\bh\\b") to "horas"
    )

    private val UNITS = arrayOf(
        "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
        "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete",
        "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
        "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve"
    )

    private val TENS = arrayOf(
        "", "", "veinte", "treinta", "cuarenta", "cincuenta",
        "sesenta", "setenta", "ochenta", "noventa"
    )

    private val HUNDREDS = arrayOf(
        "", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
        "seiscientos", "setecientos", "ochocientos", "novecientos"
    )

    fun normalizeForSpanish(rawText: String): String {
        var text = rawText.replace(EMOJI_AND_CONTROL_REGEX, " ")

        // Currency (€) -> natural Castilian words
        text = EURO_AFTER_REGEX.replace(text) { m -> formatEuro(m.groupValues[1]) }
        text = EURO_BEFORE_REGEX.replace(text) { m -> formatEuro(m.groupValues[1]) }

        // Percent & at symbol
        text = PERCENT_REGEX.replace(text) { m -> "${formatNumberToken(m.groupValues[1])} por ciento" }
        text = text.replace("%", " por ciento ")
        text = text.replace("@", " arroba ")

        // Times (e.g. 14:30 -> catorce y treinta, 09:00 -> nueve en punto)
        text = TIME_REGEX.replace(text) { m ->
            val hour = m.groupValues[1].toInt()
            val minute = m.groupValues[2].toInt()
            val hWords = if (hour == 1) "una" else numberToWords(hour.toLong())
            if (minute == 0) "$hWords en punto" else "$hWords y ${numberToWords(minute.toLong())}"
        }

        // Common Castilian abbreviations (before expanding remaining numbers so "120 km/h" stays clean)
        for ((pattern, replacement) in ABBREVIATION_RULES) {
            if (pattern.pattern == "\\bh\\b") {
                text = Regex("(\\d)\\s*h\\b").replace(text) { m -> "${m.groupValues[1]} horas" }
            } else {
                text = pattern.replace(text, replacement)
            }
        }

        // Decimals (e.g. 3,14 -> tres coma catorce)
        text = DECIMAL_REGEX.replace(text) { m ->
            "${numberToWords(m.groupValues[1].toLong())} coma ${numberToWords(m.groupValues[2].toLong())}"
        }

        // Cardinal integers (0 .. 999,999,999)
        text = INTEGER_REGEX.replace(text) { m ->
            m.value.toLongOrNull()?.let { numberToWords(it) } ?: m.value
        }

        // Clean punctuation / quotes
        text = text
            .replace('–', '—')
            .replace('‑', '-')
            .replace('_', ' ')
            .replace('\u201C', '"')
            .replace('\u201D', '"')
            .replace('\u2018', '\'')
            .replace('\u2019', '\'')
            .replace('«', '"')
            .replace('»', '"')
            .replace('[', ' ')
            .replace(']', ' ')
            .replace('|', ' ')
            .replace('#', ' ')
            .replace('→', ' ')
            .replace('←', ' ')
            .replace(Regex("[♥☆♡©\\\\]"), "")

        text = text.replace(Regex("\\s+"), " ")
            .replace(" ,", ",")
            .replace(" .", ".")
            .replace(" !", "!")
            .replace(" ?", "?")
            .replace(" ;", ";")
            .replace(" :", ":")
            .trim()

        return text
    }

    /**
     * Converts an integer in [0, 999_999_999] into Castilian Spanish words.
     */
    fun numberToWords(n: Long, apocopate: Boolean = false): String {
        if (n < 0) return "menos ${numberToWords(-n, apocopate)}"
        if (n < 30) {
            return when {
                apocopate && n == 1L -> "un"
                apocopate && n == 21L -> "veintiún"
                else -> UNITS[n.toInt()]
            }
        }
        if (n < 100) {
            val ten = (n / 10).toInt()
            val rem = (n % 10).toInt()
            return if (rem == 0) {
                TENS[ten]
            } else {
                val u = if (apocopate && rem == 1) "un" else UNITS[rem]
                "${TENS[ten]} y $u"
            }
        }
        if (n == 100L) return "cien"
        if (n < 1000) {
            val h = (n / 100).toInt()
            val rem = n % 100
            return if (rem == 0L) HUNDREDS[h] else "${HUNDREDS[h]} ${numberToWords(rem, apocopate)}"
        }
        if (n < 1_000_000) {
            val thousands = n / 1000
            val rem = n % 1000
            val prefix = if (thousands == 1L) "mil" else "${numberToWords(thousands, apocopate = true)} mil"
            return if (rem == 0L) prefix else "$prefix ${numberToWords(rem, apocopate)}"
        }
        if (n < 1_000_000_000) {
            val millions = n / 1_000_000
            val rem = n % 1_000_000
            val prefix = if (millions == 1L) {
                "un millón"
            } else {
                "${numberToWords(millions, apocopate = true)} millones"
            }
            return if (rem == 0L) prefix else "$prefix ${numberToWords(rem, apocopate)}"
        }
        return n.toString()
    }

    /**
     * Splits long text into natural sentence chunks (<= maxLen chars) so Kokoro phoneme sequences
     * stay well below the 510-token limit and each sentence gets its own situational expressiveness.
     */
    fun splitIntoChunks(rawText: String, maxLen: Int = 200): List<String> {
        val normalized = normalizeForSpanish(rawText)
        if (normalized.isEmpty()) return emptyList()

        val rawSentences = normalized.split(SENTENCE_SPLIT_REGEX)
            .map { it.trim() }
            .filter { it.isNotEmpty() }

        val result = ArrayList<String>()
        for (sentence in rawSentences) {
            if (sentence.length <= maxLen) {
                result.add(sentence)
            } else {
                val subParts = sentence.split(Regex("(?<=[,:])\\s+"))
                val buf = StringBuilder()
                for (part in subParts) {
                    if (part.length > maxLen) {
                        if (buf.isNotEmpty()) {
                            result.add(buf.toString().trim())
                            buf.setLength(0)
                        }
                        val words = part.split(' ')
                        val wBuf = StringBuilder()
                        for (w in words) {
                            if (wBuf.isNotEmpty() && wBuf.length + 1 + w.length > maxLen) {
                                result.add(wBuf.toString().trim())
                                wBuf.setLength(0)
                            }
                            if (wBuf.isNotEmpty()) wBuf.append(' ')
                            wBuf.append(w)
                        }
                        if (wBuf.isNotEmpty()) result.add(wBuf.toString().trim())
                    } else {
                        if (buf.isNotEmpty() && buf.length + 1 + part.length > maxLen) {
                            result.add(buf.toString().trim())
                            buf.setLength(0)
                        }
                        if (buf.isNotEmpty()) buf.append(' ')
                        buf.append(part)
                    }
                }
                if (buf.isNotEmpty()) result.add(buf.toString().trim())
            }
        }
        return result
    }

    private fun formatNumberToken(raw: String): String {
        val clean = raw.replace('.', ',')
        return if (clean.contains(',')) {
            val parts = clean.split(',', limit = 2)
            "${numberToWords(parts[0].toLong())} coma ${numberToWords(parts[1].toLong())}"
        } else {
            clean.toLongOrNull()?.let { numberToWords(it) } ?: raw
        }
    }

    private fun formatEuro(rawAmount: String): String {
        val normalized = rawAmount.replace('.', ',')
        return if (normalized.contains(',')) {
            val parts = normalized.split(',', limit = 2)
            val euros = parts[0].toLongOrNull() ?: 0L
            val centsRaw = parts[1].let { if (it.length == 1) "${it}0" else it }
            val cents = centsRaw.toLongOrNull() ?: 0L
            val euroWord = if (euros == 1L) "un euro" else "${numberToWords(euros)} euros"
            if (cents == 0L) {
                euroWord
            } else {
                "${numberToWords(euros)} con ${numberToWords(cents)} euros"
            }
        } else {
            val euros = normalized.toLongOrNull() ?: 0L
            if (euros == 1L) "un euro" else "${numberToWords(euros)} euros"
        }
    }
}
