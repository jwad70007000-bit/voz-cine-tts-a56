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

    /** Un número escrito: 1.500, 12,50, 968, 3.05 */
    private const val NUM = "(?:\\d{1,3}(?:\\.\\d{3})+|\\d+)(?:,\\d+)?"

    private val URL_REGEX = Regex("(?:https?://|www\\.)\\S+", RegexOption.IGNORE_CASE)
    private val ISO_DATE_REGEX = Regex("\\b(\\d{4})-([01]\\d)-([0-3]\\d)\\b")
    private val DATE_REGEX = Regex("\\b([0-3]?\\d)[/-]([01]?\\d)[/-](\\d{4})\\b")
    private val TIME_REGEX = Regex("\\b([01]?\\d|2[0-3]):([0-5]\\d)(?::[0-5]\\d)?\\s*(?:h\\b|hrs?\\b)?")
    private val PHONE_REGEX = Regex("(?<![\\d.,])([6789]\\d{2})[ .-]?(\\d{3})[ .-]?(\\d{3})(?![\\d.,]*\\d)")
    private val MONEY_AFTER_REGEX = Regex("($NUM|\\d+\\.\\d{1,2})\\s*(€|euros?\\b|\\$|dólares\\b|£|libras\\b)", RegexOption.IGNORE_CASE)
    private val MONEY_BEFORE_REGEX = Regex("(€|\\$|£)\\s*($NUM|\\d+\\.\\d{1,2})")
    private val PERCENT_REGEX = Regex("($NUM|\\d+\\.\\d+)\\s*%")
    private val ORDINAL_ER_REGEX = Regex("\\b([13])\\s*\\.?\\s*er\\b", RegexOption.IGNORE_CASE)
    private val ORDINAL_REGEX = Regex("\\b(\\d{1,2})\\s*\\.?\\s*([ºª])")
    private val MULTIPLIER_REGEX = Regex("(?<![\\p{L}\\d.,])($NUM|\\d+\\.\\d+)\\s*[x×](?![\\p{L}\\d])", RegexOption.IGNORE_CASE)
    private val NEGATIVE_NUM_REGEX = Regex("(?<![\\p{L}\\d])-\\s*($NUM|\\d+\\.\\d+)")
    private val UNIT_REGEX = Regex("(?<![\\d.,])($NUM|\\d+\\.\\d+)\\s*(km/h|khz|mah|km|kg|cm|mm|ml|mg|gb|mb|tb|hz|db|ms|seg|kw|m²|m2|ºc|°c|ºf|°f|°|m|g|l|h|w|min)(?![\\p{L}\\d])", RegexOption.IGNORE_CASE)
    private val ALPHANUM_CODE_REGEX = Regex("\\b(?:5G|4G|3D|4K|8K|CO2|H2O|MP3|MP4|iOS|macOS)\\b")
    private val ROMAN_REGEX = Regex("\\b(?=[IVXLC]{2,}\\b)(X{0,3}(?:IX|IV|V?I{0,3})|XL|L?X{0,3}(?:IX|IV|V?I{0,3}))\\b")
    private val ROMAN_ONE_LETTER_REGEX = Regex("\\b(siglo|capítulo|tomo|acto|volumen|carlos|felipe|alfonso|isabel|enrique|luis|fernando|juan|pío|benedicto|pablo|león|pedro)\\s+([IVX])\\b", RegexOption.IGNORE_CASE)
    private val NUMBER_REGEX = Regex("(?<![\\d.,])($NUM|\\d+\\.\\d{1,2})(?![\\d]|\\.\\d)(?:\\s+(\\p{L}+))?")
    private val VERSION_REGEX = Regex("\\b\\d+(?:\\.\\d{1,2}){2,}\\b")
    private val LONG_DIGITS_REGEX = Regex("\\d+")
    private val ACRONYM_REGEX = Regex("\\b[A-ZÑ]{2,6}\\b")

    private val SENTENCE_SPLIT_REGEX = Regex("(?<=[.!?…;])\\s+")

    private val ABBREVIATION_RULES = listOf(
        Regex("\\bSra\\.", RegexOption.IGNORE_CASE) to "Señora",
        Regex("\\bSrta\\.", RegexOption.IGNORE_CASE) to "Señorita",
        Regex("\\bSr\\.", RegexOption.IGNORE_CASE) to "Señor",
        Regex("\\bDra\\.", RegexOption.IGNORE_CASE) to "Doctora",
        Regex("\\bDr\\.", RegexOption.IGNORE_CASE) to "Doctor",
        Regex("\\bDña\\.", RegexOption.IGNORE_CASE) to "Doña",
        Regex("\\bAvda\\.", RegexOption.IGNORE_CASE) to "Avenida",
        Regex("\\bAv\\.", RegexOption.IGNORE_CASE) to "Avenida",
        Regex("\\bC/\\s*") to "Calle ",
        Regex("\\bkm/h\\b", RegexOption.IGNORE_CASE) to "kilómetros por hora",
        Regex("\\betc\\.", RegexOption.IGNORE_CASE) to "etcétera",
        Regex("\\bp\\.\\s*ej\\.", RegexOption.IGNORE_CASE) to "por ejemplo",
        Regex("\\bnúm\\.", RegexOption.IGNORE_CASE) to "número",
        Regex("\\bn\\.º\\s*", RegexOption.IGNORE_CASE) to "número ",
        Regex("\\bnº\\s*", RegexOption.IGNORE_CASE) to "número ",
        Regex("\\bcap\\.", RegexOption.IGNORE_CASE) to "capítulo",
        Regex("\\bvol\\.", RegexOption.IGNORE_CASE) to "volumen",
        Regex("\\bart\\.", RegexOption.IGNORE_CASE) to "artículo",
        Regex("\\baprox\\.", RegexOption.IGNORE_CASE) to "aproximadamente",
        Regex("\\bmáx\\.", RegexOption.IGNORE_CASE) to "máximo",
        Regex("\\bmín\\.", RegexOption.IGNORE_CASE) to "mínimo",
        Regex("\\bUd\\.", RegexOption.IGNORE_CASE) to "usted",
        Regex("\\bUds\\.", RegexOption.IGNORE_CASE) to "ustedes",
        Regex("\\bVd\\.", RegexOption.IGNORE_CASE) to "usted",
        Regex("\\bVds\\.", RegexOption.IGNORE_CASE) to "ustedes",
        Regex("\\bpág\\.", RegexOption.IGNORE_CASE) to "página",
        Regex("\\bEE\\.?\\s?UU\\.?") to "Estados Unidos",
        Regex("\\ba\\.\\s?C\\.") to "antes de Cristo",
        Regex("\\bd\\.\\s?C\\.") to "después de Cristo"
    )

    private val COMPOUND_RULES = listOf(
        Regex("\\bwi-?fi\\b", RegexOption.IGNORE_CASE) to "wifi",
        Regex("\\be-?mail\\b", RegexOption.IGNORE_CASE) to "email",
        Regex("\\bcheck-in\\b", RegexOption.IGNORE_CASE) to "chequin",
        Regex("\\bhip-hop\\b", RegexOption.IGNORE_CASE) to "jipjop",
        Regex("\\bstand-by\\b", RegexOption.IGNORE_CASE) to "estanbai",
        Regex("\\bnew\\s+york\\b", RegexOption.IGNORE_CASE) to "nueva york"
    )

    private val ALPHANUM_MAP = mapOf(
        "5G" to "cinco ge",
        "4G" to "cuatro ge",
        "3D" to "tres de",
        "4K" to "cuatro ka",
        "8K" to "ocho ka",
        "CO2" to "ce o dos",
        "H2O" to "hache dos o",
        "MP3" to "eme pe tres",
        "MP4" to "eme pe cuatro",
        "iOS" to "ai o ese",
        "macOS" to "mac o ese"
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

        text = URL_REGEX.replace(text, "enlace web")
        for ((pattern, replacement) in ABBREVIATION_RULES) text = pattern.replace(text, replacement)
        for ((pattern, replacement) in COMPOUND_RULES) text = pattern.replace(text, replacement)
        text = ALPHANUM_CODE_REGEX.replace(text) { m -> ALPHANUM_MAP[m.value] ?: m.value }

        text = ISO_DATE_REGEX.replace(text) { m ->
            val year = m.groupValues[1].toLong()
            val month = m.groupValues[2].toInt()
            val day = m.groupValues[3].toInt()
            if (day in 1..31 && month in 1..12) {
                "${if (day == 1) "uno" else numberToWords(day.toLong())} de ${MONTHS[month]} de ${numberToWords(year)}"
            } else m.value
        }
        text = DATE_REGEX.replace(text) { m ->
            val day = m.groupValues[1].toInt()
            val month = m.groupValues[2].toInt()
            if (day in 1..31 && month in 1..12) {
                "${if (day == 1) "uno" else numberToWords(day.toLong())} de ${MONTHS[month]} de ${numberToWords(m.groupValues[3].toLong())}"
            } else m.value
        }
        text = TIME_REGEX.replace(text) { m ->
            val hour = m.groupValues[1].toInt()
            val minute = m.groupValues[2].toInt()
            val h = feminine(numberToWords(hour.toLong()))
            val tail = if (m.value.last().isWhitespace()) " " else ""
            (if (minute == 0) "$h en punto" else "$h y ${numberToWords(minute.toLong())}") + tail
        }
        text = PHONE_REGEX.replace(text) { m ->
            m.groupValues.drop(1).joinToString(", ") { g ->
                if (g.startsWith("0")) g.map { UNITS[it - '0'] }.joinToString(" ") else numberToWords(g.toLong())
            }
        }
        text = MONEY_AFTER_REGEX.replace(text) { m -> money(m.groupValues[1], m.groupValues[2]) }
        text = MONEY_BEFORE_REGEX.replace(text) { m -> money(m.groupValues[2], m.groupValues[1]) }
        text = PERCENT_REGEX.replace(text) { m -> "${spokenNumber(m.groupValues[1])} por ciento" }
        text = text.replace("%", " por ciento ").replace("@", " arroba ").replace("&", " y ")
        text = ORDINAL_ER_REGEX.replace(text) { m ->
            when (m.groupValues[1]) {
                "1" -> "primer"
                "3" -> "tercer"
                else -> m.value
            }
        }
        text = ORDINAL_REGEX.replace(text) { m ->
            val n = m.groupValues[1].toInt()
            if (n in 1..20) ORDINALS[n] + (if (m.groupValues[2] == "ª") "a" else "o") else "${numberToWords(n.toLong())} "
        }
        text = MULTIPLIER_REGEX.replace(text) { m -> "${spokenNumber(m.groupValues[1])} por" }
        text = NEGATIVE_NUM_REGEX.replace(text) { m -> "menos ${m.groupValues[1]}" }
        text = UNIT_REGEX.replace(text) { m ->
            val (singular, plural, fem) = UNIT_NAMES.getValue(m.groupValues[2].lowercase())
            if (m.groupValues[1] == "1") "${if (fem) "una" else "un"} $singular"
            else "${spokenNumber(m.groupValues[1], if (fem) Form.FEMININE else Form.BEFORE_NOUN)} $plural"
        }
        text = ROMAN_ONE_LETTER_REGEX.replace(text) { m ->
            "${m.groupValues[1]} ${numberToWords(romanToInt(m.groupValues[2]).toLong())}"
        }
        text = ROMAN_REGEX.replace(text) { m ->
            val n = romanToInt(m.value)
            if (n in 2..39) numberToWords(n.toLong()) else m.value
        }
        text = VERSION_REGEX.replace(text) { m ->
            m.value.split('.').joinToString(" punto ") { numberToWords(it.toLong()) }
        }
        text = NUMBER_REGEX.replace(text) { m ->
            val noun = m.groupValues[2]
            val nl = noun.lowercase()
            val isMascA = nl in MASCULINE_A_NOUNS
            val form = when {
                noun.isEmpty() -> Form.PLAIN
                nl in NOT_NOUNS -> Form.PLAIN
                m.groupValues[1] == "1" && nl.endsWith("a") && nl.length > 2 && !isMascA -> Form.FEMININE
                m.groupValues[1] == "1" && nl.length > 2 -> Form.BEFORE_NOUN
                nl.endsWith("as") && !isMascA -> Form.FEMININE
                nl.endsWith("s") -> Form.BEFORE_NOUN
                else -> Form.PLAIN
            }
            spokenNumber(m.groupValues[1], form) + (if (noun.isEmpty()) "" else " $noun")
        }
        // Lo que quede con cifras (códigos, números enormes) se lee cifra a cifra
        text = LONG_DIGITS_REGEX.replace(text) { m -> " " + m.value.map { UNITS[it - '0'] }.joinToString(" ") + " " }
        text = ACRONYM_REGEX.replace(text) { m -> spellIfNeeded(m.value) }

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
            .replace('*', ' ')
            .replace('/', ' ')
            .replace('•', ' ')
            .replace('+', ' ')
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

    enum class BreakType { CLAUSE, PERIOD, QUESTION, EXCLAMATION, ELLIPSIS, PARAGRAPH }

    data class ReadingChunk(
        val text: String,
        val breakAfter: BreakType,
        val sentenceIndexInParagraph: Int,
        val sentencesInParagraph: Int,
        val isEndOfText: Boolean = false
    )

    private fun breakTypeOf(text: String): BreakType {
        val t = text.trim()
        if (t.isEmpty()) return BreakType.PERIOD
        if (t.endsWith("…") || t.endsWith("...")) return BreakType.ELLIPSIS
        return when (t.last()) {
            '?' -> BreakType.QUESTION
            '!' -> BreakType.EXCLAMATION
            ',', ';', '—', ':' -> BreakType.CLAUSE
            else -> BreakType.PERIOD
        }
    }

    /**
     * Splits text into structured chunks preserving paragraph breaks (`\n`) and, when
     * [deleiteClauseSplit] is enabled, splitting long sentences at natural breath clauses.
     */
    fun splitIntoReadingChunks(
        rawText: String,
        deleiteClauseSplit: Boolean = true,
        maxLen: Int = 185
    ): List<ReadingChunk> {
        val paragraphs = rawText.split(Regex("\\r?\\n+"))
            .map { normalizeForSpanish(it) }
            .filter { it.isNotEmpty() }
        if (paragraphs.isEmpty()) return emptyList()

        val result = ArrayList<ReadingChunk>()
        for ((pIdx, para) in paragraphs.withIndex()) {
            val rawSentences = para.split(SENTENCE_SPLIT_REGEX)
                .map { it.trim() }
                .filter { it.isNotEmpty() }
            if (rawSentences.isEmpty()) continue

            val paraChunks = ArrayList<Triple<String, BreakType, Int>>()
            for ((sIdx, sent) in rawSentences.withIndex()) {
                if (deleiteClauseSplit && sent.length > 105 &&
                    (sent.contains(',') || sent.contains(';') || sent.contains('—'))
                ) {
                    val parts = sent.split(Regex("(?<=[,;—:])\\s+"))
                        .map { it.trim() }
                        .filter { it.isNotEmpty() }
                    var buf = ""
                    for (pt in parts) {
                        if (pt.length > maxLen) {
                            if (buf.isNotEmpty()) {
                                paraChunks.add(Triple(buf, breakTypeOf(buf), sIdx))
                                buf = ""
                            }
                            splitByWords(pt, maxLen).forEach { w ->
                                paraChunks.add(Triple(w, breakTypeOf(w), sIdx))
                            }
                        } else if (buf.isEmpty()) {
                            buf = pt
                        } else if (buf.length + 1 + pt.length <= 95) {
                            buf = "$buf $pt"
                        } else if (buf.length >= 28) {
                            paraChunks.add(Triple(buf, breakTypeOf(buf), sIdx))
                            buf = pt
                        } else {
                            buf = "$buf $pt"
                        }
                    }
                    if (buf.isNotEmpty()) {
                        paraChunks.add(Triple(buf, breakTypeOf(buf), sIdx))
                    }
                } else if (sent.length <= maxLen) {
                    paraChunks.add(Triple(sent, breakTypeOf(sent), sIdx))
                } else {
                    val subParts = sent.split(Regex("(?<=[,:])\\s+"))
                        .map { it.trim() }
                        .filter { it.isNotEmpty() }
                    val buf = StringBuilder()
                    for (part in subParts) {
                        if (part.length > maxLen) {
                            if (buf.isNotEmpty()) {
                                val t = buf.toString().trim()
                                paraChunks.add(Triple(t, breakTypeOf(t), sIdx))
                                buf.setLength(0)
                            }
                            splitByWords(part, maxLen).forEach { w ->
                                paraChunks.add(Triple(w, breakTypeOf(w), sIdx))
                            }
                        } else {
                            if (buf.isNotEmpty() && buf.length + 1 + part.length > maxLen) {
                                val t = buf.toString().trim()
                                paraChunks.add(Triple(t, breakTypeOf(t), sIdx))
                                buf.setLength(0)
                            }
                            if (buf.isNotEmpty()) buf.append(' ')
                            buf.append(part)
                        }
                    }
                    if (buf.isNotEmpty()) {
                        val t = buf.toString().trim()
                        paraChunks.add(Triple(t, breakTypeOf(t), sIdx))
                    }
                }
            }

            val totalSents = maxOf(1, rawSentences.size)
            val isLastPara = pIdx == paragraphs.lastIndex
            for ((cIdx, item) in paraChunks.withIndex()) {
                val (txt, brk, sIdx) = item
                val isLastInPara = cIdx == paraChunks.lastIndex
                val finalBreak = if (isLastInPara && !isLastPara) BreakType.PARAGRAPH else brk
                result.add(
                    ReadingChunk(
                        text = txt,
                        breakAfter = finalBreak,
                        sentenceIndexInParagraph = sIdx,
                        sentencesInParagraph = totalSents,
                        isEndOfText = isLastInPara && isLastPara
                    )
                )
            }
        }
        return result
    }

    private fun splitByWords(part: String, maxLen: Int): List<String> {
        val out = ArrayList<String>()
        val wBuf = StringBuilder()
        for (w in part.split(' ')) {
            if (w.isEmpty()) continue
            if (wBuf.isNotEmpty() && wBuf.length + 1 + w.length > maxLen) {
                out.add(wBuf.toString().trim())
                wBuf.setLength(0)
            }
            if (wBuf.isNotEmpty()) wBuf.append(' ')
            wBuf.append(w)
        }
        if (wBuf.isNotEmpty()) out.add(wBuf.toString().trim())
        return out
    }

    /**
     * Splits long text into natural sentence chunks (<= maxLen chars) so the first audio
     * arrives quickly and each sentence gets its own situational expressiveness.
     */
    fun splitIntoChunks(rawText: String, maxLen: Int = 200): List<String> {
        return splitIntoReadingChunks(rawText, deleiteClauseSplit = false, maxLen = maxLen).map { it.text }
    }

    private enum class Form { PLAIN, BEFORE_NOUN, FEMININE }

    private val MONTHS = arrayOf(
        "", "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
        "septiembre", "octubre", "noviembre", "diciembre"
    )
    private val ORDINALS = arrayOf(
        "", "primer", "segund", "tercer", "cuart", "quint", "sext", "séptim", "octav", "noven", "décim",
        "undécim", "duodécim", "decimotercer", "decimocuart", "decimoquint",
        "decimosext", "decimoséptim", "decimoctav", "decimonoven", "vigésim"
    )
    private val NOT_NOUNS = setOf(
        "por", "para", "con", "sin", "que", "del", "era", "fue", "está", "hasta", "contra",
        "es", "más", "menos", "tres", "dos", "seis", "las", "los", "pues", "además", "mas",
        "de", "a", "en", "y", "o", "al", "el", "la", "e", "u"
    )
    private val MASCULINE_A_NOUNS = setOf(
        "día", "días", "mapa", "mapas", "tema", "temas", "problema", "problemas",
        "sistema", "sistemas", "programa", "programas", "planeta", "planetas",
        "idioma", "idiomas", "clima", "climas", "poema", "poemas", "dilema", "dilemas",
        "esquema", "esquemas", "drama", "dramas", "síntoma", "síntomas",
        "panorama", "panoramas", "fantasma", "fantasmas", "sofá", "sofás",
        "agua", "área", "alma", "hacha", "aula", "arma", "hambre"
    )
    private val UNIT_NAMES: Map<String, Triple<String, String, Boolean>> = mapOf(
        "km/h" to Triple("kilómetro por hora", "kilómetros por hora", false),
        "khz" to Triple("kilohercio", "kilohercios", false),
        "hz" to Triple("hercio", "hercios", false),
        "db" to Triple("decibelio", "decibelios", false),
        "ms" to Triple("milisegundo", "milisegundos", false),
        "seg" to Triple("segundo", "segundos", false),
        "mah" to Triple("miliamperio hora", "miliamperios hora", false),
        "kw" to Triple("kilovatio", "kilovatios", false),
        "w" to Triple("vatio", "vatios", false),
        "km" to Triple("kilómetro", "kilómetros", false),
        "kg" to Triple("kilo", "kilos", false),
        "cm" to Triple("centímetro", "centímetros", false),
        "mm" to Triple("milímetro", "milímetros", false),
        "ml" to Triple("mililitro", "mililitros", false),
        "mg" to Triple("miligramo", "miligramos", false),
        "gb" to Triple("giga", "gigas", false),
        "mb" to Triple("mega", "megas", false),
        "tb" to Triple("tera", "teras", false),
        "m²" to Triple("metro cuadrado", "metros cuadrados", false),
        "m2" to Triple("metro cuadrado", "metros cuadrados", false),
        "ºc" to Triple("grado", "grados", false),
        "°c" to Triple("grado", "grados", false),
        "ºf" to Triple("grado fahrenheit", "grados fahrenheit", false),
        "°f" to Triple("grado fahrenheit", "grados fahrenheit", false),
        "°" to Triple("grado", "grados", false),
        "m" to Triple("metro", "metros", false),
        "g" to Triple("gramo", "gramos", false),
        "l" to Triple("litro", "litros", false),
        "h" to Triple("hora", "horas", true),
        "min" to Triple("minuto", "minutos", false)
    )
    private val LETTER_NAMES = mapOf(
        'A' to "a", 'B' to "be", 'C' to "ce", 'D' to "de", 'E' to "e", 'F' to "efe", 'G' to "ge",
        'H' to "hache", 'I' to "i", 'J' to "jota", 'K' to "ka", 'L' to "ele", 'M' to "eme",
        'N' to "ene", 'Ñ' to "eñe", 'O' to "o", 'P' to "pe", 'Q' to "cu", 'R' to "erre",
        'S' to "ese", 'T' to "te", 'U' to "u", 'V' to "uve", 'W' to "uve doble", 'X' to "equis",
        'Y' to "i griega", 'Z' to "zeta"
    )
    private val SPELLED = setOf(
        "DNI", "IA", "URL", "USB", "ITV", "APK", "UE", "API", "IBI", "ADN", "ONG", "CEO",
        "AI", "UCI", "IBM", "PDF", "GPS", "HDMI", "IPC", "PIB", "IRPF",
        "OMS", "FMI", "BOE", "BBVA", "FBI", "CPU", "GPU", "TV", "PC", "DVD", "TTS",
        "BMW", "CNN", "BBC", "NBA", "NFL", "CIA", "SMS", "NFC", "SSD", "HDD",
        "RGB", "LCD", "VPN", "DNS", "SSL", "TLS", "SQL", "XML", "CSS", "HTML", "PHP"
    )

    private fun spellIfNeeded(acronym: String): String {
        val hasVowel = acronym.any { it in "AEIOU" }
        return if (acronym in SPELLED || !hasVowel) {
            acronym.map { LETTER_NAMES[it] ?: it.toString() }.joinToString(" ")
        } else acronym
    }

    private fun romanToInt(roman: String): Int {
        val value = mapOf('I' to 1, 'V' to 5, 'X' to 10, 'L' to 50, 'C' to 100)
        var total = 0
        val r = roman.uppercase()
        for (i in r.indices) {
            val v = value[r[i]] ?: return 0
            total += if (i + 1 < r.length && v < (value[r[i + 1]] ?: 0)) -v else v
        }
        return total
    }

    private fun feminine(words: String): String = words
        .replace(Regex("veintiuno$"), "veintiuna")
        .replace(Regex("\\buno$"), "una")
        .replace("cientos", "cientas")
        .replace("quinientos", "quinientas")

    /** «1.500» -> mil quinientos; «3,05» -> tres coma cero cinco; «21» + euros -> veintiún. */
    private fun spokenNumber(raw: String, form: Form = Form.PLAIN): String {
        val thousands = Regex("\\d{1,3}(?:\\.\\d{3})+(?:,\\d+)?").matches(raw)
        val clean = if (thousands) raw.replace(".", "") else raw.replace('.', ',')
        val whole = clean.substringBefore(',').toLongOrNull()
        if (whole == null || whole > 999_999_999L) return raw.filter { it.isDigit() }.map { UNITS[it - '0'] }.joinToString(" ")
        val decimals = clean.substringAfter(',', "")
        if (decimals.isEmpty()) {
            return when (form) {
                Form.PLAIN -> numberToWords(whole)
                Form.BEFORE_NOUN -> numberToWords(whole, apocopate = true)
                Form.FEMININE -> feminine(numberToWords(whole))
            }
        }
        val zeros = decimals.takeWhile { it == '0' }.length
        val rest = decimals.drop(zeros).take(6)
        val tail = List(zeros) { "cero" } + (if (rest.isEmpty()) emptyList() else listOf(numberToWords(rest.toLong())))
        return "${numberToWords(whole)} coma ${tail.joinToString(" ")}"
    }

    private fun money(raw: String, symbol: String): String {
        val thousands = Regex("\\d{1,3}(?:\\.\\d{3})+(?:,\\d+)?").matches(raw)
        val clean = if (thousands) raw.replace(".", "") else raw.replace('.', ',')
        val whole = clean.substringBefore(',').toLongOrNull() ?: return raw
        val centsRaw = clean.substringAfter(',', "")
        val cents = if (centsRaw.isEmpty()) 0L else centsRaw.padEnd(2, '0').take(2).toLong()
        val pounds = symbol == "£" || symbol.startsWith("libra", ignoreCase = true)
        val name = when {
            pounds -> if (whole == 1L) "libra" else "libras"
            symbol == "$" || symbol.startsWith("dólar", ignoreCase = true) -> if (whole == 1L) "dólar" else "dólares"
            else -> if (whole == 1L) "euro" else "euros"
        }
        val amount = when {
            pounds -> feminine(numberToWords(whole))
            else -> numberToWords(whole, apocopate = true)
        }
        val of = if (whole >= 1_000_000L && whole % 1_000_000L == 0L) " de" else ""
        return "$amount$of $name" + (if (cents == 0L) "" else " con ${numberToWords(cents)}")
    }
}
