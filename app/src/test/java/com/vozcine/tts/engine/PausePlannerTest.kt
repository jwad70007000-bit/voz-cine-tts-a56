package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PausePlannerTest {

    private fun chunk(
        text: String,
        brk: SpanishTextNormalizer.BreakType,
        isEnd: Boolean = false
    ) = SpanishTextNormalizer.ReadingChunk(
        text = text,
        breakAfter = brk,
        sentenceIndexInParagraph = 0,
        sentencesInParagraph = 1,
        isEndOfText = isEnd
    )

    @Test
    fun endOfTextProducesZeroPause() {
        val p = PausePlanner.pauseMs(
            chunk("Final.", SpanishTextNormalizer.BreakType.PERIOD, isEnd = true),
            chunkIndex = 0,
            situation = Situation.DELEITE_LECTURA,
            mode = VoiceMode.DELEITE
        )
        assertEquals(0, p)
    }

    @Test
    fun deleiteOrdersClausePeriodAndParagraphPauses() {
        val text = "Una frase de longitud media para medir pausas."
        val clause = PausePlanner.pauseMs(chunk(text, SpanishTextNormalizer.BreakType.CLAUSE), 1, Situation.DELEITE_LECTURA, VoiceMode.DELEITE)
        val period = PausePlanner.pauseMs(chunk(text, SpanishTextNormalizer.BreakType.PERIOD), 1, Situation.DELEITE_LECTURA, VoiceMode.DELEITE)
        val para = PausePlanner.pauseMs(chunk(text, SpanishTextNormalizer.BreakType.PARAGRAPH), 1, Situation.DELEITE_LECTURA, VoiceMode.DELEITE)

        assertTrue("Expected clause < period < para, got $clause, $period, $para", clause < period && period < para)
        assertTrue("Total paragraph silence (gap + 120 ms margin) should be 700-1150 ms: ${para + 120}", (para + 120) in 700..1150)
    }

    @Test
    fun pausesAreDeterministicForSameChunk() {
        val c = chunk("La luna brillaba sobre el río.", SpanishTextNormalizer.BreakType.PERIOD)
        val a = PausePlanner.pauseMs(c, 3, Situation.DELEITE_LECTURA, VoiceMode.DELEITE)
        val b = PausePlanner.pauseMs(c, 3, Situation.DELEITE_LECTURA, VoiceMode.DELEITE)
        assertEquals(a, b)
    }
}
