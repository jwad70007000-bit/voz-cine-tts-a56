package com.vozcine.tts.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

class RenderPlanTest {

    @Test
    fun situationsStaySameSpeaker() {
        val pitches = Situation.entries.map { RenderPlan.of(VoiceProfile(), it).pitch }
        assertTrue(pitches.max() / pitches.min() < 1.10f)
    }

    @Test
    fun deeperVoiceKeepsTheSameSpeed() {
        for (m in listOf(0f, 0.5f, 1f)) {
            val plan = RenderPlan.of(VoiceProfile(maturity = m), Situation.PROFESIONAL_CLARA)
            assertEquals(1f, plan.lengthScale / plan.pitch, 1e-3f)
        }
    }

    @Test
    fun masterNeverClipsAndSurvivesSilence() {
        val plan = RenderPlan.of(VoiceProfile(), Situation.AUTORIDAD_ALERTA)
        val loud = FloatArray(22050) { (1.5 * sin(2 * PI * 200 * it / 22050)).toFloat() }
        val out = CinemaMaster.process(loud, 22050, plan)
        assertTrue(out.all { it.isFinite() && abs(it) < 1f })
        assertTrue(CinemaMaster.process(FloatArray(1000), 22050, plan).all { it == 0f })
        assertEquals(0, CinemaMaster.process(FloatArray(0), 22050, plan).size)
    }

    @Test
    fun encodesPhonemesWithPadding() {
        val ids = mapOf('^' to longArrayOf(1), '_' to longArrayOf(0), '$' to longArrayOf(2), 'a' to longArrayOf(14))
        assertNotNull(PiperInput.encode("a", ids))
        assertArrayEquals(longArrayOf(1, 0, 14, 0, 2), PiperInput.encode("a", ids))
        assertNull(PiperInput.encode("...", ids))
    }
}
