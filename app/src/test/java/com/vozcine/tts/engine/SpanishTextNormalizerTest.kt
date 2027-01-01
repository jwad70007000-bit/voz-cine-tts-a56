package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SpanishTextNormalizerTest {

    @Test
    fun expandsCurrencyPercentAtAndAbbreviations() {
        val out = SpanishTextNormalizer.normalizeForSpanish(
            "El Sr. García pagó 12,50 € con un 20% de descuento. Contacto: hola@ejemplo.es, etc. 😊"
        )
        assertTrue(out.contains("Señor García"))
        assertTrue(out.contains("12 con 50 euros"))
        assertTrue(out.contains("20 por ciento"))
        assertTrue(out.contains("arroba"))
        assertTrue(out.contains("etcétera"))
        assertFalse(out.contains("😊"))
    }

    @Test
    fun expandsEuroBeforeAmountAndKmH() {
        val out = SpanishTextNormalizer.normalizeForSpanish("Velocidad 120 km/h y multa de €50.")
        assertTrue(out.contains("kilómetros por hora"))
        assertTrue(out.contains("50 euros"))
    }

    @Test
    fun wrapsTextInSpanishTagsAndAddsPeriod() {
        val wrapped = SpanishTextNormalizer.wrapForSupertonic("Hola mundo", "es")
        assertTrue(wrapped.startsWith("<es>"))
        assertTrue(wrapped.endsWith(".</es>"))
    }

    @Test
    fun splitsLongTextIntoRespectfulChunks() {
        val text = "Primera frase corta. ¡Segunda frase urgente! " +
            "Una tercera frase deliberadamente larga, con varias cláusulas separadas por comas, " +
            "para comprobar que el segmentador nunca supera el límite máximo y mantiene pausas naturales, " +
            "incluso cuando el párrafo contiene bastante información adicional sobre el tema."
        val chunks = SpanishTextNormalizer.splitIntoChunks(text, maxLen = 120)
        assertTrue(chunks.size >= 4)
        chunks.forEach { assertTrue("Chunk too long: ${it.length}", it.length <= 120) }
        assertEquals("Primera frase corta.", chunks[0])
        assertEquals("¡Segunda frase urgente!", chunks[1])
    }
}
