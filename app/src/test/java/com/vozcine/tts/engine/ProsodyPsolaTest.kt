package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.random.Random

class ProsodyPsolaTest {

    @Test
    fun expandsContourAndRaisesYesNoQuestions() {
        val sr = 22050
        val basePlan = RenderPlan.of(
            VoiceProfile(mode = VoiceMode.DELEITE, maturity = 0f, expressiveness = 0.28f),
            Situation.DELEITE_LECTURA
        )
        val highExprPlan = RenderPlan.of(
            VoiceProfile(mode = VoiceMode.DELEITE, maturity = 0f, expressiveness = 1.40f),
            Situation.DELEITE_LECTURA
        )
        // Por encima de la mediana: mayor expansión produce F0 más alta
        val fBase = ProsodyPsola.computeTargetF0(10000.0, 230.0, 195.0, 0, 44100, sr, basePlan)
        val fHigh = ProsodyPsola.computeTargetF0(10000.0, 230.0, 195.0, 0, 44100, sr, highExprPlan)
        assertTrue("Expected higher expansion ($fHigh) > lower expansion ($fBase)", fHigh > fBase)

        // Pregunta total: sube claramente al final respecto a la mediana
        val qPlan = basePlan.copy(isYesNoQuestion = true, contourExpand = 0.35f, pitch = 1.0f)
        val fTail = ProsodyPsola.computeTargetF0(43000.0, 175.0, 195.0, 0, 44100, sr, qPlan)
        assertTrue("Expected yes/no question tail ($fTail) >> median (195)", fTail > 225.0)
    }

    @Test
    fun protectsMinimumFloorAbove140Hz() {
        val sr = 22050
        val plan = RenderPlan.of(VoiceProfile(), Situation.DELEITE_LECTURA)
        for (orig in listOf(95.0, 115.0, 130.0, 140.0)) {
            val f = ProsodyPsola.computeTargetF0(38000.0, orig, 190.0, 0, 44100, sr, plan)
            assertTrue("Expected F0 >= 140 Hz for orig=$orig, got $f", f >= 140.0)
        }
    }

    @Test
    fun preservesUnvoicedNoiseVerbatimAndStaysFinite() {
        val sr = 22050
        val rng = Random(7)
        val noise = FloatArray(sr / 2) { (rng.nextFloat() * 2f - 1f) * 0.25f }
        val plan = RenderPlan.of(VoiceProfile(), Situation.DELEITE_LECTURA)
        val out = ProsodyPsola.process(noise, sr, plan)
        assertEquals(noise.size, out.size)
        for (i in noise.indices) {
            assertEquals("Unvoiced sample changed at $i", noise[i], out[i], 1e-6f)
        }

        // Señal sonora armónica + silencio + bordes
        val voiced = FloatArray(sr) { i ->
            val env = if (i < sr / 20 || i > sr - sr / 20) 0f else 0.4f
            env * (sin(2.0 * PI * 190.0 * i / sr).toFloat() + 0.3f * sin(2.0 * PI * 380.0 * i / sr).toFloat())
        }
        val outVoiced = ProsodyPsola.process(voiced, sr, plan.copy(contourExpand = 0.45f, isYesNoQuestion = true))
        assertTrue(outVoiced.isNotEmpty())
        assertTrue(outVoiced.all { it.isFinite() && abs(it) < 1.5f })
    }
}
