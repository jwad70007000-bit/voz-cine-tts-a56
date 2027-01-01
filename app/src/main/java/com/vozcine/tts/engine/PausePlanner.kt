package com.vozcine.tts.engine

import kotlin.math.abs

/**
 * Calcula pausas respiratorias naturales y desiguales según puntuación, longitud de la frase,
 * salto de párrafo y una pequeña variación humana determinista.
 */
object PausePlanner {

    private const val CHUNK_PAD_COMP_MS = 120

    fun pauseMs(
        chunk: SpanishTextNormalizer.ReadingChunk,
        chunkIndex: Int,
        situation: Situation,
        mode: VoiceMode,
        externalRate: Float = 1.0f
    ): Int {
        if (chunk.isEndOfText) return 0
        val rate = externalRate.coerceIn(0.5f, 2.5f)
        val lengthBonus = (chunk.text.length / 130f).coerceIn(0f, 1f)

        val baseMs = if (mode == VoiceMode.DELEITE) {
            when (chunk.breakAfter) {
                SpanishTextNormalizer.BreakType.CLAUSE -> 190f + 60f * lengthBonus
                SpanishTextNormalizer.BreakType.PERIOD -> 485f + 110f * lengthBonus
                SpanishTextNormalizer.BreakType.QUESTION,
                SpanishTextNormalizer.BreakType.EXCLAMATION -> 530f + 80f * lengthBonus
                SpanishTextNormalizer.BreakType.ELLIPSIS -> 620f
                SpanishTextNormalizer.BreakType.PARAGRAPH -> 890f + 70f * lengthBonus
            }
        } else {
            when (chunk.breakAfter) {
                SpanishTextNormalizer.BreakType.PARAGRAPH -> 760f + 60f * lengthBonus
                SpanishTextNormalizer.BreakType.CLAUSE -> 160f + 40f * lengthBonus
                else -> situation.pauseAfterMs.toFloat()
            }
        }

        // Pequeña variación humana determinista (±14 %) descontando los 120 ms de margen del clip
        val h = abs("$chunkIndex:${chunk.text}".hashCode())
        val jitter = 0.86f + (h % 29) * 0.01f
        val targetTotal = (baseMs * jitter / rate).toInt().coerceIn(160, 1400)
        return (targetTotal - CHUNK_PAD_COMP_MS).coerceAtLeast(40)
    }
}
