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
    fun tooShortTakeIsStronglyPenalized() {
        val sr = 22050
        val full = FloatArray(sr * 3) { (0.35 * sin(2.0 * PI * 180.0 * it / sr)).toFloat() }
        val cutShort = FloatArray(sr) { (0.35 * sin(2.0 * PI * 180.0 * it / sr)).toFloat() }
        val sFull = TakeScorer.score(full, sr, phonemeCount = 60, targetPitch = 0.96f, lengthScale = 1.05f)
        val sShort = TakeScorer.score(cutShort, sr, phonemeCount = 60, targetPitch = 0.96f, lengthScale = 1.05f)
        assertTrue("Expected full ($sFull) much higher than cutShort ($sShort)", sFull - sShort > 25f)
    }

    @Test
    fun lowMaleLikeEndingIsPenalized() {
        val sr = 22050
        val n = sr
        val female = FloatArray(n) { (0.35 * sin(2.0 * PI * 175.0 * it / sr)).toFloat() }
        val low = FloatArray(n) { (0.35 * sin(2.0 * PI * 115.0 * it / sr)).toFloat() }
        val sFem = TakeScorer.score(female, sr, phonemeCount = 20, targetPitch = 1.0f, lengthScale = 1.0f)
        val sLow = TakeScorer.score(low, sr, phonemeCount = 20, targetPitch = 1.0f, lengthScale = 1.0f)
        assertTrue("Expected female ($sFem) > low ($sLow)", sFem > sLow + 20f)
    }

    @Test
    fun silenceReturnsLowFiniteScore() {
        val s = TakeScorer.score(FloatArray(10000), 22050)
        assertTrue("Expected finite score", s.isFinite())
        assertTrue("Expected very low score for silence: $s", s <= -50f)
    }
}
