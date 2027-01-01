package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CastilianPhonemizerTest {

    @Test
    fun enforcesPeninsularCastilianDistincion() {
        val gracias = CastilianPhonemizer.phonemizeWord("gracias")
        assertTrue("gracias must contain θ (distinción): $gracias", gracias.contains('θ'))
        assertTrue("gracias must contain s: $gracias", gracias.contains('s'))

        val corazon = CastilianPhonemizer.phonemizeWord("corazón")
        assertTrue("corazón must contain θ: $corazon", corazon.contains('θ'))

        val decision = CastilianPhonemizer.phonemizeWord("decisión")
        assertTrue("decisión must contain θ: $decision", decision.contains('θ'))
        assertTrue("decisión must contain s: $decision", decision.contains('s'))

        val cine = CastilianPhonemizer.phonemizeWord("cine")
        assertTrue("cine must start with θ: $cine", cine.startsWith("θ"))

        val zapato = CastilianPhonemizer.phonemizeWord("zapato")
        assertTrue("zapato must start with θ: $zapato", zapato.startsWith("θ"))

        val voz = CastilianPhonemizer.phonemizeWord("voz")
        assertTrue("voz must end with θ: $voz", voz.endsWith("θ"))

        val casa = CastilianPhonemizer.phonemizeWord("casa")
        assertTrue("casa must contain s: $casa", casa.contains('s'))
        assertFalse("casa must NOT contain θ: $casa", casa.contains('θ'))
    }

    @Test
    fun handlesSpanishDigraphsConsonantsAndStress() {
        assertTrue(CastilianPhonemizer.phonemizeWord("chico").contains('ʧ'))
        assertTrue(CastilianPhonemizer.phonemizeWord("español").contains('ɲ'))
        assertTrue(CastilianPhonemizer.phonemizeWord("lluvia").contains('ʎ'))
        assertTrue(CastilianPhonemizer.phonemizeWord("gente").startsWith("x"))
        assertTrue(CastilianPhonemizer.phonemizeWord("mujer").contains('x'))
        assertTrue(CastilianPhonemizer.phonemizeWord("perro").contains('r'))
        assertTrue(CastilianPhonemizer.phonemizeWord("pero").contains('ɾ'))
        assertFalse(CastilianPhonemizer.phonemizeWord("guerra").contains('u'))
        assertTrue(CastilianPhonemizer.phonemizeWord("pingüino").contains('w'))
        assertFalse(CastilianPhonemizer.phonemizeWord("queso").contains('u'))
        assertEquals("mˈuj", CastilianPhonemizer.phonemizeWord("muy"))
        assertEquals("kˈamaɾa", CastilianPhonemizer.phonemizeWord("cámara"))
        assertEquals("telˈefono", CastilianPhonemizer.phonemizeWord("teléfono"))
        assertEquals("θjuðˈað", CastilianPhonemizer.phonemizeWord("ciudad"))
    }

    @Test
    fun stripsInvertedPunctuationAndPreservesStandardPunctuation() {
        val out = CastilianPhonemizer.phonemize("¿Cómo estás? ¡Atención, gracias!")
        assertFalse(out.contains('¿'))
        assertFalse(out.contains('¡'))
        assertTrue(out.contains('?'))
        assertTrue(out.contains('!'))
        assertTrue(out.contains('θ'))
    }
}
