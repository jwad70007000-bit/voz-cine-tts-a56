package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

class TimeStretchWsolaTest {

    @Test
    fun stretchesDurationAccuratelyAt15xAnd20x() {
        val sr = 22050
        val n = sr * 2
        val tone = FloatArray(n) { i ->
            (0.4 * sin(2.0 * PI * 200.0 * i / sr) + 0.15 * sin(2.0 * PI * 400.0 * i / sr)).toFloat()
        }

        val y10 = TimeStretchWsola.stretch(tone, sr, 1.0f)
        assertEquals(tone.size, y10.size)

        val y15 = TimeStretchWsola.stretch(tone, sr, 1.5f)
        val ratio15 = tone.size.toFloat() / y15.size
        assertTrue("Expected ~1.5x speedup, got $ratio15", ratio15 in 1.42f..1.58f)

        val y20 = TimeStretchWsola.stretch(tone, sr, 2.0f)
        val ratio20 = tone.size.toFloat() / y20.size
        assertTrue("Expected ~2.0x speedup, got $ratio20", ratio20 in 1.88f..2.12f)
    }

    @Test
    fun preservesPitchWithinTwoPercentWhenSpeedingUp() {
        val sr = 22050
        val targetHz = 210f
        val tone = FloatArray(sr * 2) { i ->
            (0.45 * sin(2.0 * PI * targetHz * i / sr)).toFloat()
        }
        val stretched = TimeStretchWsola.stretch(tone, sr, 1.5f)
        val estHz = estimateHz(stretched, sr)
        val errPct = abs(estHz - targetHz) / targetHz * 100f
        assertTrue("Expected pitch ~$targetHz Hz (±2%), got $estHz Hz ($errPct%)", errPct <= 2.0f)
        assertTrue(stretched.all { it.isFinite() })
    }

    @Test
    fun handlesSilenceAndShortArraysSafely() {
        val sr = 22050
        val silence = FloatArray(sr)
        val outSil = TimeStretchWsola.stretch(silence, sr, 1.5f)
        assertTrue(outSil.all { it == 0f && it.isFinite() })

        val tiny = FloatArray(50) { 0.1f }
        assertEquals(tiny.size, TimeStretchWsola.stretch(tiny, sr, 1.5f).size)
        assertEquals(0, TimeStretchWsola.stretch(FloatArray(0), sr, 1.5f).size)
    }

    private fun estimateHz(x: FloatArray, sr: Int): Float {
        val start = x.size / 4
        val len = 1024
        val minLag = sr / 360
        val maxLag = sr / 90
        var e0 = 0.0
        for (i in 0 until len) e0 += x[start + i] * x[start + i]
        var lag = minLag
        var bestR = -1.0
        var bestLag = minLag
        while (lag <= maxLag) {
            var sum = 0.0
            for (i in 0 until len) sum += x[start + i] * x[start + i + lag]
            val r = sum / e0
            if (r > bestR) {
                bestR = r
                bestLag = lag
            }
            if (r > 0.95) {
                // Encontrar el máximo local exacto del primer periodo fundamental
                var peakR = r
                var peakLag = lag
                var next = lag + 1
                while (next <= maxLag) {
                    var s2 = 0.0
                    for (i in 0 until len) s2 += x[start + i] * x[start + i + next]
                    val r2 = s2 / e0
                    if (r2 >= peakR) {
                        peakR = r2
                        peakLag = next
                        next++
                    } else break
                }
                return sr.toFloat() / peakLag
            }
            lag++
        }
        return sr.toFloat() / bestLag
    }
}
