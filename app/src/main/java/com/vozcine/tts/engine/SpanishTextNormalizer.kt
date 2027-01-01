package com.vozcine.tts.engine

import java.text.Normalizer

/**
 * Castilian Spanish (es-ES) text normalizer and sentence chunker for Supertonic-3.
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

    private val EURO_AFTER_REGEX = Regex("(\\d+(?:[.,]\\d{1,2})?)\\s*€")
    private val EURO_BEFORE_REGEX = Regex("€\\s*(\\d+(?:[.,]\\d{1,2})?)")
    private val PERCENT_REGEX = Regex("(\\d+(?:[.,]\\d+)?)\\s*%")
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
        Regex("\\bUds\\.", RegexOption.IGNORE_CASE) to "ustedes"
    )

    fun normalizeForSpanish(rawText: String): String {
        var text = rawText.replace(EMOJI_AND_CONTROL_REGEX, " ")

        // Currency (€) -> natural Spanish reading
        text = EURO_AFTER_REGEX.replace(text) { m -> formatEuro(m.groupValues[1]) }
        text = EURO_BEFORE_REGEX.replace(text) { m -> formatEuro(m.groupValues[1]) }

        // Percent & at symbol
        text = PERCENT_REGEX.replace(text) { m -> "${m.groupValues[1]} por ciento" }
        text = text.replace("%", " por ciento ")
        text = text.replace("@", " arroba ")

        // Common Castilian abbreviations
        for ((pattern, replacement) in ABBREVIATION_RULES) {
            text = pattern.replace(text, replacement)
        }

        // Clean problematic punctuation / quotes
        text = text
            .replace('–', '-')
            .replace('‑', '-')
            .replace('—', '-')
            .replace('_', ' ')
            .replace('\u201C', '"')
            .replace('\u201D', '"')
            .replace('\u2018', '\'')
            .replace('\u2019', '\'')
            .replace('´', '\'')
            .replace('`', '\'')
            .replace('[', ' ')
            .replace(']', ' ')
            .replace('|', ' ')
            .replace('#', ' ')
            .replace('→', ' ')
            .replace('←', ' ')
            .replace(Regex("[♥☆♡©\\\\]"), "")

        // Collapse whitespace and tidy spacing around punctuation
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
     * Prepare a single chunk for Supertonic-3 Unicode indexing:
     * NFKD decomposition + terminal punctuation + <es>...</es> tags.
     */
    fun wrapForSupertonic(chunk: String, lang: String = "es"): String {
        var text = normalizeForSpanish(chunk)
        if (text.isEmpty()) return ""
        val last = text.last()
        if (last !in ".!?;:,'\")]}…") {
            text += "."
        }
        val nfkd = Normalizer.normalize(text, Normalizer.Form.NFKD)
        return "<$lang>$nfkd</$lang>"
    }

    /**
     * Splits long text into natural sentence chunks (<= maxLen chars) so Android TTS
     * starts playing quickly and each sentence gets its own situational expressiveness.
     */
    fun splitIntoChunks(rawText: String, maxLen: Int = 240): List<String> {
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
                // Split overly long sentence on commas/colons, then words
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

    private fun formatEuro(rawAmount: String): String {
        val normalized = rawAmount.replace('.', ',')
        return if (normalized.contains(',')) {
            val parts = normalized.split(',', limit = 2)
            val euros = parts[0]
            val cents = parts[1].trimEnd('0')
            if (cents.isEmpty()) {
                "$euros euros"
            } else {
                val paddedCents = if (parts[1].length == 1) "${parts[1]}0" else parts[1]
                "$euros con $paddedCents euros"
            }
        } else {
            "$normalized euros"
        }
    }
}
