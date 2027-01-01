package com.vozcine.tts.engine

import java.io.InputStream
import java.util.Locale
import java.util.zip.GZIPInputStream

/**
 * Texto en castellano de España -> fonemas IPA, en el mismo formato con el que se entrenó la voz
 * (espeak-ng `es`). Tres pasos:
 *
 * 1. Diccionario con las ~60.000 palabras más usadas (pronunciación de referencia).
 * 2. Reglas para las palabras que no están en el diccionario.
 * 3. Enlace entre palabras: «la vida» -> β, «un beso» -> m, etc.
 */
object CastilianPhonemizer {

    @Volatile
    private var lexicon: Map<String, String> = emptyMap()

    val lexiconSize: Int get() = lexicon.size

    /** Carga el diccionario comprimido: una línea por palabra, `palabra<TAB>fonemas`. */
    fun loadLexicon(input: InputStream) {
        val map = HashMap<String, String>(90_000)
        GZIPInputStream(input.buffered()).bufferedReader(Charsets.UTF_8).useLines { lines ->
            for (line in lines) {
                val tab = line.indexOf('\t')
                if (tab > 0) map[line.substring(0, tab)] = line.substring(tab + 1)
            }
        }
        lexicon = map
    }

    private val TOKEN_REGEX = Regex("[\\p{L}]+|[,.;:!?¿¡—…\"()]")
    private const val PAUSE = ",.;:!?¿¡—…\"()"

    fun phonemize(text: String): String {
        val out = StringBuilder()
        var previous = ""          // fonemas de la palabra anterior, vacío tras una pausa
        var needSpace = false
        for (match in TOKEN_REGEX.findAll(text.replace("...", "…"))) {
            val token = match.value
            if (token.length == 1 && token[0] in PAUSE) {
                when (token[0]) {
                    '¿', '¡' -> {}       // la voz no usa signos de apertura
                    '—', '"', '(', ')' -> if (out.isNotEmpty() && out.last() !in PAUSE) {
                        out.append(',')
                        needSpace = true
                    }
                    '…' -> { out.append("..."); needSpace = true }
                    else -> { out.append(token); needSpace = true }
                }
                previous = ""
                continue
            }
            var word = phonemizeWord(token)
            if (word.isEmpty()) continue
            if (previous.isNotEmpty()) {
                // La «n» final se adapta a lo que viene detrás
                val first = word.firstOrNull { it !in "ˈˌ" }
                if (previous.endsWith("n") && out.endsWith("n")) {
                    val adapted = when (first) {
                        'b', 'p', 'm' -> 'm'
                        'ɡ' -> 'ŋ'
                        else -> 'n'
                    }
                    out.setCharAt(out.lastIndex, adapted)
                }
                word = softenInitial(previous, word)
            }
            if (needSpace) out.append(' ')
            out.append(word)
            needSpace = true
            previous = word
        }
        var result = out.toString().trim().trimEnd(',')
        if (result.isNotEmpty() && result.last() !in ".!?;:") result += "."
        return result
    }

    /** b, d, g suaves cuando la palabra va enlazada con la anterior. */
    private fun softenInitial(previous: String, word: String): String {
        val last = previous.last()
        val afterNasal = last == 'n' || last == 'm' || last == 'ŋ'
        return when {
            word.startsWith("b") && !afterNasal -> "β" + word.substring(1)
            word.startsWith("ɡ") && !afterNasal -> "ɣ" + word.substring(1)
            word.startsWith("d") && !afterNasal && last != 'l' -> "ð" + word.substring(1)
            else -> word
        }
    }

    /**
     * Adaptaciones fonéticas castellanas para extranjerismos y nombres propios extranjeros
     * frecuentes (todas comprobadas contra los símbolos de voz.json; usa 'ɡ' IPA, nunca 'g').
     */
    private val PRONUNCIATION_OVERRIDES: Map<String, String> = mapOf(
        // Tecnología, apps e Internet
        "whatsapp" to "ɡwatsˈap",
        "google" to "ɡˈuɣel",
        "youtube" to "ʝutˈub",
        "netflix" to "nˈetfliks",
        "spotify" to "espotifˈaɪ",
        "iphone" to "ˈaɪfon",
        "android" to "andɾˈoɪð",
        "bluetooth" to "blutˈuθ",
        "wifi" to "ɡwˈifi",
        "streaming" to "estɾˈimiŋ",
        "podcast" to "pˈodkast",
        "marketing" to "mˈaɾketiŋ",
        "email" to "imˈeɪl",
        "software" to "sˈoftweɾ",
        "hardware" to "xˈaɾðweɾ",
        "smartphone" to "esmˈaɾtfon",
        "app" to "ˈap",
        "cloud" to "klˈaʊð",
        "startup" to "estaɾtˈap",
        "feedback" to "fˈiðβak",
        "ranking" to "rˈaŋkiŋ",
        "parking" to "pˈaɾkiŋ",
        "camping" to "kˈampiŋ",
        "catering" to "kˈateɾiŋ",
        "running" to "rˈaniŋ",
        "coaching" to "kˈotʃiŋ",
        "spoiler" to "espˈoɪleɾ",
        "thriller" to "θɾˈileɾ",
        "trailer" to "tɾˈeɪleɾ",
        "flashback" to "flˈaʃβak",
        "bestseller" to "bestsˈeleɾ",
        "hacker" to "xˈakeɾ",
        "gamer" to "ɡˈeɪmeɾ",
        "selfie" to "sˈelfi",
        "weekend" to "wikˈend",
        "github" to "ɡitxˈab",
        "chatgpt" to "tʃˌat xˈe pˈe tˈe",
        "whisper" to "wˈispeɾ",
        "twitter" to "twˈiteɾ",
        "instagram" to "ˈinstaɣɾam",
        "facebook" to "fˈeɪsβuk",
        "amazon" to "ˈamaθon",
        "apple" to "ˈapel",
        "microsoft" to "mˈaɪkɾosoft",
        "zoom" to "θˈum",
        "chat" to "tʃˈat",
        "link" to "lˈiŋk",
        "web" to "wˈeb",

        // Cultura, comida y ocio
        "jazz" to "ʝˈas",
        "rock" to "rˈok",
        "show" to "ʃˈoʊ",
        "whisky" to "wˈiski",
        "sandwich" to "sˈandwitʃ",
        "burger" to "bˈuɾɣeɾ",
        "pizza" to "pˈitsa",
        "croissant" to "kɾwasˈan",
        "chef" to "tʃˈef",
        "boutique" to "butˈik",
        "ballet" to "balˈe",
        "gourmet" to "ɡuɾmˈe",
        "tour" to "tˈuɾ",
        "chequin" to "tʃekˈin",
        "jipjop" to "xipxˈop",
        "estanbai" to "estambˈaɪ",

        // Nombres propios y marcas extranjeras frecuentes
        "hawkins" to "xˈokins",
        "shakespeare" to "ʃˈekspiɾ",
        "washington" to "ɡwˈaʃiŋton",
        "hollywood" to "xˈoliwuð",
        "cambridge" to "kˈembɾitʃ",
        "oxford" to "ˈoksfoɾð",
        "einstein" to "ˈaɪnstaɪn",
        "turing" to "tˈuɾiŋ",
        "tesla" to "tˈesla",
        "samsung" to "sˈamsuŋ",
        "nintendo" to "nintˈendo",
        "playstation" to "pleɪstˈeɪʃon",
        "volkswagen" to "folksβˈaɣen",
        "mercedes" to "meɾθˈeðes",
        "porsche" to "pˈoɾʃe",
        "peugeot" to "peʊʃˈo"
    )

    val overrideCount: Int get() = PRONUNCIATION_OVERRIDES.size

    fun phonemizeWord(rawWord: String): String {
        val word = rawWord.lowercase(Locale("es", "ES"))
        PRONUNCIATION_OVERRIDES[word]?.let { return it }
        lexicon[word]?.let { return it }
        return phonemizeByRules(word)
    }

    // ---------------------------------------------------------------------------------------
    // Reglas
    // ---------------------------------------------------------------------------------------

    private val UNSTRESSED = setOf(
        "el", "la", "los", "las", "de", "del", "al", "a", "en", "con", "por", "para", "sin", "que",
        "y", "e", "o", "u", "me", "te", "se", "le", "les", "lo", "nos", "os", "mi", "tu", "su",
        "mis", "tus", "sus", "si", "ni"
    )

    private class Unit(val ph: String, val vowel: Char = '\u0000', val accented: Boolean = false) {
        val isVowel: Boolean get() = vowel != '\u0000'
        val strong: Boolean get() = vowel == 'a' || vowel == 'e' || vowel == 'o'
    }

    fun phonemizeByRules(word: String): String {
        if (word.length > 7 && word.endsWith("mente")) {
            val base = phonemizeWord(word.dropLast(5))
            return base + "mˈente"
        }
        val units = letters(word)
        if (units.none { it.isVowel }) return units.joinToString("") { it.ph }

        // Sílabas: cada una es la lista de vocales que se pronuncian juntas
        val syllables = ArrayList<MutableList<Int>>()
        for ((i, unit) in units.withIndex()) {
            if (!unit.isVowel) continue
            val prev = syllables.lastOrNull()?.last()
            val joins = prev != null && prev == i - 1 && run {
                val a = units[prev]
                val closedWeakAccent = (!a.strong && a.accented) || (!unit.strong && unit.accented)
                val bothStrong = a.strong && unit.strong
                val sameVowel = a.vowel == unit.vowel
                !closedWeakAccent && !bothStrong && !sameVowel && syllables.last().size < 3
            }
            if (joins) syllables.last().add(i) else syllables.add(mutableListOf(i))
        }

        var stressed = syllables.indexOfFirst { s -> s.any { units[it].accented } }
        if (stressed < 0) {
            stressed = when {
                syllables.size == 1 -> 0
                word.last() in "aeiouns" -> syllables.size - 2
                else -> syllables.size - 1       // incluye la «y» final: estoy, rey, Paraguay
            }
        }

        val rendered = Array(units.size) { units[it].ph }
        val nuclei = IntArray(syllables.size)
        for ((s, syl) in syllables.withIndex()) {
            val nucleus = syl.firstOrNull { units[it].accented }
                ?: syl.firstOrNull { units[it].strong }
                ?: syl.last()
            nuclei[s] = nucleus
            for (i in syl) {
                if (i == nucleus) continue
                val v = units[i].vowel
                rendered[i] = when {
                    i < nucleus -> if (v == 'i') "j" else if (v == 'u') "w" else v.toString()
                    units[nucleus].strong -> if (v == 'i') "ɪ" else if (v == 'u') "ʊ" else v.toString()
                    else -> v.toString()
                }
            }
        }
        if (word !in UNSTRESSED) {
            rendered[nuclei[stressed]] = "ˈ" + rendered[nuclei[stressed]]
            if (stressed >= 2) rendered[nuclei[0]] = "ˌ" + rendered[nuclei[0]]
        }
        // El acento se escribe delante de la vocal o de la semivocal: «bwˈeno»
        return rendered.joinToString("")
    }

    private fun letters(word: String): List<Unit> {
        val out = ArrayList<Unit>(word.length + 2)
        fun c(ph: String) { out.add(Unit(ph)) }
        fun v(ch: Char, accented: Boolean) { out.add(Unit(ch.toString(), ch, accented)) }
        fun front(ch: Char) = ch in "eiéí"
        fun vowel(ch: Char) = ch in "aeiouáéíóúü"
        val n = word.length
        var i = 0
        while (i < n) {
            val ch = word[i]
            val next = if (i + 1 < n) word[i + 1] else '\u0000'
            val next2 = if (i + 2 < n) word[i + 2] else '\u0000'
            val start = out.isEmpty()
            val last = out.lastOrNull()?.ph.orEmpty()
            val nasal = last == "n" || last == "m" || last == "ŋ"
            // Al cerrar sílaba suenan firmes: ad-mitir, sig-no
            val closing = next != '\u0000' && !vowel(next) && next !in "lrhy"
            when (ch) {
                'a', 'e', 'i', 'o', 'u' -> v(ch, false)
                'á', 'à', 'â', 'ä' -> v('a', ch == 'á')
                'é', 'è', 'ê', 'ë' -> v('e', ch == 'é')
                'í', 'ì', 'î', 'ï' -> v('i', ch == 'í')
                'ó', 'ò', 'ô', 'ö' -> v('o', ch == 'ó')
                'ú', 'ù', 'û' -> v('u', ch == 'ú')
                'ü' -> v('u', false)
                'b', 'v' -> c(if (start || nasal || closing || i == n - 1) "b" else "β")
                'c' -> when {
                    next == 'h' -> { c("tʃ"); i++ }
                    front(next) -> c("θ")
                    else -> c("k")
                }
                'ç', 'z' -> c("θ")
                'd' -> c(if (start || nasal || closing || i == n - 1) "d" else "ð")
                'f' -> c("f")
                'g' -> when {
                    front(next) -> c("x")
                    else -> {
                        c(if (start || nasal || closing || i == n - 1) "ɡ" else "ɣ")
                        if (next == 'u' && front(next2)) i++
                    }
                }
                'h' -> {}
                'j' -> c("x")
                'k' -> c("k")
                'l' -> if (next == 'l') { c("ʎ"); i++ } else c("l")
                'm' -> c("m")
                'n' -> c(
                    when {
                        next == 'b' || next == 'v' || next == 'p' -> "m"
                        next == 'g' && !front(next2) -> "ŋ"
                        next == 'j' || (next == 'g' && front(next2)) -> "ŋ"
                        else -> "n"
                    }
                )
                'ñ' -> c("ɲ")
                'p' -> if (!(next == 's' && start)) c("p")
                'q' -> { c("k"); if (next == 'u') i++ }
                'r' -> when {
                    next == 'r' -> { c("r"); i++ }
                    start || last == "n" || last == "l" || last == "s" -> c("r")
                    else -> c("ɾ")
                }
                's' -> if (next == 'h') { c("ʃ"); i++ } else c("s")
                't' -> c("t")
                'w' -> c("w")
                'x' -> c(if (start) "s" else "ks")
                'y' -> if (next == '\u0000' || !vowel(next)) v('i', false) else c("ʝ")
                else -> {}
            }
            i++
        }
        return out
    }
}
