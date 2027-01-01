package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SpanishTextNormalizerTest {

    @Test
    fun convertsCardinalNumbersToCastilianWords() {
        assertEquals("cero", SpanishTextNormalizer.numberToWords(0))
        assertEquals("quince", SpanishTextNormalizer.numberToWords(15))
        assertEquals("veinticuatro", SpanishTextNormalizer.numberToWords(24))
        assertEquals("cien", SpanishTextNormalizer.numberToWords(100))
        assertEquals("ciento cuarenta y cinco", SpanishTextNormalizer.numberToWords(145))
        assertEquals("dos mil veintisiete", SpanishTextNormalizer.numberToWords(2027))
    }

    @Test
    fun expandsTimesCurrencyPercentAtAndAbbreviations() {
        val out = SpanishTextNormalizer.normalizeForSpanish(
            "El Sr. García llegó a las 14:30 y pagó 12,50 € con un 25% de descuento. hola@ejemplo.es, etc. 😊"
        )
        assertTrue(out.contains("Señor García"))
        assertTrue(out.contains("catorce y treinta"))
        assertTrue(out.contains("doce euros con cincuenta"))
        assertTrue(out.contains("veinticinco por ciento"))
        assertTrue(out.contains("arroba"))
        assertTrue(out.contains("etcétera"))
        assertFalse(out.contains("😊"))
    }

    @Test
    fun expandsEuroBeforeAmountAndKmH() {
        val out = SpanishTextNormalizer.normalizeForSpanish("Velocidad 120 km/h y multa de €50.")
        assertTrue(out.contains("kilómetros por hora"))
        assertTrue(out.contains("ciento veinte"))
        assertTrue(out.contains("cincuenta euros"))
    }

    @Test
    fun splitsLongTextIntoChunks() {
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

    private fun says(input: String, expected: String) =
        assertEquals(expected, SpanishTextNormalizer.normalizeForSpanish(input))

    @Test
    fun readsNumbersTheSpanishWay() {
        says("Cuesta 1.500 €.", "Cuesta mil quinientos euros.")
        says("Hace 3,05 grados.", "Hace tres coma cero cinco grados.")
        says("Quedan 21 euros y 21 casas.", "Quedan veintiún euros y veintiuna casas.")
        says("A las 21:00 cenamos.", "A las veintiuna en punto cenamos.")
        says("El 01/01/2027.", "El uno de enero de dos mil veintisiete.")
        says("El siglo XXI.", "El siglo veintiuno.")
        says("Abre el PDF.", "Abre el pe de efe.")
        says("Tengo 1 gato.", "Tengo un gato.")
    }

    @Test
    fun preservesParagraphsAndSentenceIndicesInReadingChunks() {
        val text = "Primera frase. Segunda frase.\n\nTercera frase en nuevo párrafo, " +
            "con una cláusula lo bastante larga como para respirar con naturalidad, " +
            "y seguir leyendo con calma durante horas.\n\n¿Cuarta frase?"
        val chunks = SpanishTextNormalizer.splitIntoReadingChunks(text, deleiteClauseSplit = true)
        assertTrue(chunks.any { it.breakAfter == SpanishTextNormalizer.BreakType.PARAGRAPH })
        assertTrue(chunks.any { it.breakAfter == SpanishTextNormalizer.BreakType.CLAUSE })
        assertTrue(chunks.last().isEndOfText)
        assertEquals(0, chunks[0].sentenceIndexInParagraph)
        assertEquals(2, chunks[0].sentencesInParagraph)
        assertEquals(1, chunks[1].sentenceIndexInParagraph)
        assertEquals(SpanishTextNormalizer.BreakType.PARAGRAPH, chunks[1].breakAfter)
    }
}
