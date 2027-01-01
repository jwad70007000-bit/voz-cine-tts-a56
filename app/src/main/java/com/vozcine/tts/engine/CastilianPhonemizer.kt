package com.vozcine.tts.engine

import java.util.Locale

/**
 * Deterministic Peninsular Castilian Spanish (es-ES) grapheme-to-phoneme converter
 * aligned to Kokoro-82M v1.0 IPA vocabulary and espeak-ng -v es distinción rules:
 *
 * - `c` before `e, i, é, í` -> `θ` (Castilian distinción, NEVER merged with `s`)
 * - `z` -> `θ` (always)
 * - `s` -> `s`
 * - `j`, `ge`, `gi` -> `x`
 * - `ch` -> `ʧ`
 * - `ñ` -> `ɲ`
 * - `ll` -> `ʎ`
 * - `rr` / word-initial `r` / post-`l,n,s` `r` -> `r`; single `r` -> `ɾ`
 * - `b/v` lenition (`b`/`β`), `d` lenition (`d`/`ð`), `g` lenition (`ɡ`/`ɣ`)
 * - Spanish RAE syllabification + primary stress mark `ˈ` before the stressed vowel.
 */
object CastilianPhonemizer {

    private val UNSTRESSED_WORDS = setOf(
        "el", "la", "los", "las", "un", "una", "unos", "unas",
        "de", "del", "al", "a", "en", "con", "por", "para", "sin",
        "que", "y", "e", "o", "u", "me", "te", "se", "le", "les",
        "lo", "nos", "os", "mi", "tu", "su", "mis", "tus", "sus",
        "si", "ni"
    )

    private val STRONG_VOWELS = setOf('a', 'e', 'o', 'á', 'é', 'ó')
    private val WEAK_VOWELS = setOf('i', 'u', 'ü', 'í', 'ú')
    private val ACCENTED_VOWELS = setOf('á', 'é', 'í', 'ó', 'ú')

    private val TOKEN_REGEX = Regex("[\\p{L}]+|[,.;:!?—…\"()]")

    fun phonemize(text: String): String {
        val cleaned = text
            .replace("¿", "")
            .replace("¡", "")
            .replace("...", "…")
            .trim()
        if (cleaned.isEmpty()) return ""

        val out = StringBuilder()
        var prevEndsWithSpace = true
        val matches = TOKEN_REGEX.findAll(cleaned).toList()

        for ((idx, m) in matches.withIndex()) {
            val tok = m.value
            if (tok.length == 1 && !tok[0].isLetter()) {
                // Keep punctuation directly attached to preceding word
                out.append(tok)
                if (tok in ",.;:!?—…") {
                    out.append(' ')
                    prevEndsWithSpace = true
                }
            } else {
                if (!prevEndsWithSpace && idx > 0) {
                    out.append(' ')
                }
                out.append(phonemizeWord(tok))
                prevEndsWithSpace = false
            }
        }

        var result = out.toString().replace(Regex("\\s+"), " ").trim()
        if (result.isNotEmpty() && result.last() !in ".!?;:…") {
            result += "."
        }
        return result
    }

    fun phonemizeWord(rawWord: String): String {
        val word = rawWord.lowercase(Locale("es", "ES"))
        if (word.isEmpty()) return ""

        // Special single-letter words
        if (word == "y") return "i"
        if (word == "o") return "o"
        if (word == "u") return "u"
        if (word == "a") return "a"
        if (word == "e") return "e"

        val isUnstressed = word in UNSTRESSED_WORDS
        val segments = transcribeLetters(word)
        if (segments.isEmpty()) return ""

        if (!isUnstressed) {
            val stressIdx = findStressedSegmentIndex(word, segments)
            if (stressIdx in segments.indices) {
                segments[stressIdx] = "ˈ" + segments[stressIdx]
            }
        }

        return segments.joinToString("")
    }

    private data class LetterInfo(val char: Char, val isVowel: Boolean)

    private fun transcribeLetters(word: String): MutableList<String> {
        val out = ArrayList<String>(word.length + 2)
        val n = word.length
        var i = 0
        var prevPhoneme = ""

        fun isFrontVowel(c: Char): Boolean = c == 'e' || c == 'i' || c == 'é' || c == 'í'
        fun isVowelChar(c: Char): Boolean = c in STRONG_VOWELS || c in WEAK_VOWELS
        fun isWordInitial(): Boolean = out.isEmpty()
        fun afterNasal(): Boolean = prevPhoneme == "m" || prevPhoneme == "n" || prevPhoneme == "ŋ"
        fun afterLNS(): Boolean = prevPhoneme == "l" || prevPhoneme == "n" || prevPhoneme == "s"

        fun emit(ph: String) {
            if (ph.isNotEmpty()) {
                out.add(ph)
                prevPhoneme = ph
            }
        }

        while (i < n) {
            val c = word[i]
            val next = if (i + 1 < n) word[i + 1] else '\u0000'
            val next2 = if (i + 2 < n) word[i + 2] else '\u0000'

            when (c) {
                'a', 'á' -> emit("a")
                'e', 'é' -> emit("e")
                'o', 'ó' -> emit("o")
                'i', 'í' -> {
                    val unstressed = c == 'i'
                    val prevIsStrong = i > 0 && word[i - 1] in STRONG_VOWELS
                    val nextIsVowel = next != '\u0000' && isVowelChar(next)
                    if (unstressed && nextIsVowel && next != 'i' && next != 'í') {
                        emit("j")
                    } else if (unstressed && prevIsStrong) {
                        emit("j")
                    } else {
                        emit("i")
                    }
                }
                'u', 'ú', 'ü' -> {
                    val unstressed = c == 'u' || c == 'ü'
                    val prevIsStrong = i > 0 && word[i - 1] in STRONG_VOWELS
                    val nextIsVowel = next != '\u0000' && isVowelChar(next)
                    if (c == 'ü') {
                        emit("w")
                    } else if (unstressed && nextIsVowel && next != 'u' && next != 'ú') {
                        emit("w")
                    } else if (unstressed && prevIsStrong) {
                        emit("w")
                    } else {
                        emit("u")
                    }
                }
                'h' -> {
                    // Silent in Spanish (except digraph 'ch', handled under 'c')
                }
                'c' -> {
                    when {
                        next == 'h' -> {
                            emit("ʧ")
                            i++
                        }
                        isFrontVowel(next) -> emit("θ") // Castilian distinción!
                        else -> emit("k")
                    }
                }
                'z' -> emit("θ") // Castilian distinción!
                's' -> emit("s")
                'q' -> {
                    emit("k")
                    if (next == 'u' && isFrontVowel(next2)) {
                        i++ // Skip silent 'u' in 'que'/'qui'
                    }
                }
                'g' -> {
                    when {
                        isFrontVowel(next) -> emit("x") // ge, gi -> /x/
                        next == 'ü' && isFrontVowel(next2) -> {
                            emit(if (isWordInitial() || afterNasal()) "ɡ" else "ɣ")
                            emit("w")
                            i++ // ü already emitted as w
                        }
                        next == 'u' && isFrontVowel(next2) -> {
                            emit(if (isWordInitial() || afterNasal()) "ɡ" else "ɣ")
                            i++ // Skip silent 'u' in 'gue'/'gui'
                        }
                        else -> emit(if (isWordInitial() || afterNasal()) "ɡ" else "ɣ")
                    }
                }
                'j' -> emit("x")
                'ñ' -> emit("ɲ")
                'l' -> {
                    if (next == 'l') {
                        emit("ʎ") // Authentic Peninsular Castilian palatal lateral
                        i++
                    } else {
                        emit("l")
                    }
                }
                'y' -> {
                    val isWordFinal = i == n - 1
                    val nextIsCons = next == '\u0000' || !isVowelChar(next)
                    if (isWordFinal || nextIsCons) {
                        val afterVowel = i > 0 && isVowelChar(word[i - 1])
                        emit(if (afterVowel) "j" else "i")
                    } else {
                        emit("ʝ")
                    }
                }
                'r' -> {
                    when {
                        next == 'r' -> {
                            emit("r")
                            i++
                        }
                        isWordInitial() || afterLNS() -> emit("r")
                        else -> emit("ɾ")
                    }
                }
                'b', 'v' -> {
                    emit(if (isWordInitial() || afterNasal()) "b" else "β")
                }
                'd' -> {
                    emit(if (isWordInitial() || prevPhoneme == "l" || prevPhoneme == "n") "d" else "ð")
                }
                'n' -> {
                    // Velarize /n/ before /k, g, x/ (e.g. pingüino, cinco, ángel)
                    val nextIsVelar = next == 'k' || next == 'q' || next == 'j' ||
                        (next == 'g' && !isFrontVowel(next2)) ||
                        (next == 'c' && next2 != 'h' && !isFrontVowel(next2))
                    emit(if (nextIsVelar) "ŋ" else "n")
                }
                'm' -> emit("m")
                'p' -> emit("p")
                't' -> emit("t")
                'f' -> emit("f")
                'k' -> emit("k")
                'w' -> emit("w")
                'x' -> {
                    if (isWordInitial()) {
                        emit("s")
                    } else if (next != '\u0000' && !isVowelChar(next)) {
                        emit("ks")
                    } else {
                        emit("ks")
                    }
                }
                else -> {}
            }
            i++
        }
        return out
    }

    /**
     * Finds the segment index of the stressed vowel using RAE Spanish orthography:
     * 1. Explicit written accent (`á, é, í, ó, ú`).
     * 2. Ends in vowel, `n`, or `s` -> penultimate syllable.
     * 3. Ends in any other consonant -> final syllable.
     *
     * Note: maps segment vowel nuclei directly from the original spelling indices so
     * diphthongs/hiatus (`decisión`, `ciudad`, `cámara`, `teléfono`, `gracias`) are exact.
     */
    private fun findStressedSegmentIndex(word: String, segments: List<String>): Int {
        // Build syllable nuclei from the vowel positions in `word`
        val vowelChars = ArrayList<Char>()
        val vowelWordIdx = ArrayList<Int>()
        var i = 0
        while (i < word.length) {
            val c = word[i]
            val prev = if (i > 0) word[i - 1] else '\u0000'
            val next = if (i + 1 < word.length) word[i + 1] else '\u0000'
            // Skip silent 'u' in qu/gu before e/i
            val isSilentU = c == 'u' && (prev == 'q' || prev == 'g') &&
                (next == 'e' || next == 'i' || next == 'é' || next == 'í')
            if (!isSilentU && (c in STRONG_VOWELS || c in WEAK_VOWELS)) {
                vowelChars.add(c)
                vowelWordIdx.add(i)
            } else if (c == 'y' && i == word.length - 1) {
                vowelChars.add('i')
                vowelWordIdx.add(i)
            }
            i++
        }

        if (vowelChars.isEmpty()) return -1

        // Group adjacent vowels into Spanish syllables (diphthongs vs hiatus)
        val syllables = ArrayList<MutableList<Int>>() // indices into vowelChars
        for (vIdx in vowelChars.indices) {
            if (syllables.isEmpty()) {
                syllables.add(mutableListOf(vIdx))
                continue
            }
            val prevVIdx = syllables.last().last()
            val adjacentInWord = (vowelWordIdx[vIdx] - vowelWordIdx[prevVIdx] == 1) ||
                (vowelWordIdx[vIdx] - vowelWordIdx[prevVIdx] == 2 && word[vowelWordIdx[prevVIdx] + 1] == 'h')
            if (adjacentInWord) {
                val c1 = vowelChars[prevVIdx]
                val c2 = vowelChars[vIdx]
                val bothStrong = (c1 in STRONG_VOWELS || c1 in setOf('í', 'ú')) &&
                    (c2 in STRONG_VOWELS || c2 in setOf('í', 'ú'))
                val bothWeak = (c1 == 'i' || c1 == 'u' || c1 == 'ü') &&
                    (c2 == 'i' || c2 == 'u' || c2 == 'ü')
                if (bothStrong) {
                    syllables.add(mutableListOf(vIdx)) // hiatus
                } else if (bothWeak || (c1 in STRONG_VOWELS && c2 in setOf('i', 'u')) ||
                    (c1 in setOf('i', 'u', 'ü') && c2 in STRONG_VOWELS)
                ) {
                    syllables.last().add(vIdx) // diphthong
                } else {
                    syllables.add(mutableListOf(vIdx))
                }
            } else {
                syllables.add(mutableListOf(vIdx))
            }
        }

        // Determine stressed syllable index
        var stressedSyl = -1
        for ((sIdx, syl) in syllables.withIndex()) {
            if (syl.any { vowelChars[it] in ACCENTED_VOWELS }) {
                stressedSyl = sIdx
                break
            }
        }
        if (stressedSyl == -1) {
            val lastChar = word.last()
            stressedSyl = if (syllables.size == 1) {
                0
            } else if (lastChar in STRONG_VOWELS || lastChar in WEAK_VOWELS || lastChar == 'n' || lastChar == 's' || lastChar == 'y') {
                syllables.size - 2
            } else {
                syllables.size - 1
            }
        }

        // Pick the nucleus vowel within that syllable (accented > strong > last weak)
        val sylVowels = syllables[stressedSyl]
        val targetVowelNum = sylVowels.firstOrNull { vowelChars[it] in ACCENTED_VOWELS }
            ?: sylVowels.firstOrNull { vowelChars[it] in STRONG_VOWELS }
            ?: sylVowels.last()

        // Map targetVowelNum to the matching vowel/glide index inside `segments`
        val vowelSegmentPositions = ArrayList<Int>()
        for ((segIdx, seg) in segments.withIndex()) {
            if (seg in setOf("a", "e", "i", "o", "u")) {
                vowelSegmentPositions.add(segIdx)
            }
        }
        if (vowelSegmentPositions.isEmpty()) return -1

        // Map by syllable count from the end if glides collapsed some positions
        if (vowelSegmentPositions.size == vowelChars.size) {
            return vowelSegmentPositions[targetVowelNum]
        }
        // Fallback: count stressed syllable position from the end among true vowel segments
        val distFromEnd = syllables.size - 1 - stressedSyl
        val idx = (vowelSegmentPositions.size - 1 - distFromEnd).coerceIn(0, vowelSegmentPositions.lastIndex)
        return vowelSegmentPositions[idx]
    }
}
