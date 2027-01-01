package com.vozcine.tts.engine

import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin
import kotlin.random.Random

class TakeScorerTest {

    @Test
    fun cleanToneScoresHigherThanNoisyTone() {
        val sr = 22050
        val n = sr / 2
        val clean = FloatArray(n) { (0.4 * sin(2.0 * PI * 180.0 * it / sr)).toFloat() }
        val rng = Random(42)
        val noisy = FloatArray(n) { clean[it] + (rng.nextFloat() * 2f - 1f) * 0.25f }

        val sClean = TakeScorer.score(clean, sr)
        val sNoisy = TakeScorer.score(noisy, sr)
        assertTrue("Expected clean ($sClean) > noisy ($sNoisy)", sClean > sNoisy)
    }

    @Test
    fun silenceReturnsLowFiniteScore() {
        val s = TakeScorer.score(FloatArray(10000), 22050)
        assertTrue("Expected finite score", s.isFinite())
        assertTrue("Expected very low score for silence: $s", s <= -50f)
    }
}
