package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File

class CastilianPhonemizerTest {

    @Before
    fun load() {
        CastilianPhonemizer.loadLexicon(File("src/main/assets/castellano/diccionario.bin").inputStream())
        assertTrue(CastilianPhonemizer.lexiconSize > 50_000)
    }

    @Test
    fun separatesTwelveMinimalPairs() {
        val pairs = listOf(
            "casa" to "caza",
            "coser" to "cocer",
            "siervo" to "ciervo",
            "poso" to "pozo",
            "sima" to "cima",
            "tasa" to "taza",
            "asar" to "azar",
            "sumo" to "zumo",
            "seda" to "ceda",
            "seno" to "ceno",
            "siento" to "ciento",
            "abrasar" to "abrazar"
        )
        for ((s, z) in pairs) {
            val phS = CastilianPhonemizer.phonemizeWord(s)
            val phZ = CastilianPhonemizer.phonemizeWord(z)
            assertTrue("$s -> $phS debe no tener θ", 'θ' !in phS)
            assertTrue("$z -> $phZ debe tener θ", 'θ' in phZ)
        }
    }

    @Test
    fun stressesWordsEndingInY() {
        assertEquals("estˈoɪ", CastilianPhonemizer.phonemizeWord("estoy"))
        assertEquals("estˈoɪ", CastilianPhonemizer.phonemizeByRules("estoy"))
        assertEquals("pˌaɾaɣwˈaɪ", CastilianPhonemizer.phonemizeByRules("paraguay"))
    }

    @Test
    fun linksWordsLikeNaturalSpeech() {
        assertTrue(CastilianPhonemizer.phonemize("la vida").startsWith("la βˈiða"))
        assertTrue(CastilianPhonemizer.phonemize("un beso").startsWith("ˈum bˈeso"))
        assertTrue(CastilianPhonemizer.phonemize("Vida").startsWith("bˈiða"))
    }

    @Test
    fun rulesAgreeWithTheDictionary() {
        val clean = Regex("[ˌː]")
        var total = 0
        var same = 0
        for (word in listOf(
            "guerra", "pingüino", "calle", "mayo", "reloj", "usted", "causa", "reina", "país", "búho",
            "transporte", "mañana", "chico", "honra", "alrededor", "enviar", "césped", "israel", "signo", "admitir"
        )) {
            total++
            val a = CastilianPhonemizer.phonemizeWord(word).replace(clean, "").replace('ɛ', 'e')
            val b = CastilianPhonemizer.phonemizeByRules(word).replace(clean, "")
            if (a == b) same++ else println("$word: $a / $b")
        }
        assertTrue("$same de $total", same >= total - 2)
    }

    @Test
    fun endsWithPunctuationAndSkipsOpeningMarks() {
        val out = CastilianPhonemizer.phonemize("¿Cómo estás? ¡Gracias")
        assertTrue(out, '¿' !in out && '¡' !in out && '?' in out && out.endsWith("."))
    }
}
