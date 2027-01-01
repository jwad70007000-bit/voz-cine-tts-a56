package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceStyleEngineTest {

    private fun fakeTables(): Map<String, FloatArray> {
        return VoiceStyleEngine.ALL_VOICES.associateWith { name ->
            val base = (VoiceStyleEngine.ALL_VOICES.indexOf(name) + 1).toFloat() * 0.1f
            FloatArray(VoiceStyleEngine.TABLE_FLOATS) { base }
        }
    }

    @Test
    fun weightsSumToOneAndKeepCastilianAnchorDominant() {
        val engine = VoiceStyleEngine(fakeTables())
        val extreme = VoiceProfile(
            maturity = 1.0f,
            authority = 1.0f,
            cinemaSmooth = 1.0f,
            expressiveness = 1.5f
        )
        for (sit in Situation.entries) {
            val weights = engine.computeWeights(extreme, sit)
            val sum = weights.values.sum()
            assertEquals("Weights must sum to 1.0 for $sit", 1.0f, sum, 1e-4f)
            val dora = weights[VoiceStyleEngine.ANCHOR_VOICE] ?: 0f
            assertTrue("ef_dora must remain >= 0.62 for $sit (was $dora)", dora >= 0.62f - 1e-4f)
            val alex = weights[VoiceStyleEngine.VOICE_ALEX] ?: 0f
            assertTrue("em_alex must stay <= 0.08 (was $alex)", alex <= 0.08f + 1e-4f)
        }
    }

    @Test
    fun computeStyleVectorClampsTokenLengthAndReturnsFinite256() {
        val engine = VoiceStyleEngine(fakeTables())
        val vNeg = engine.computeStyleVector(VoiceProfile(), Situation.CINE_NARRACION, -5)
        val vOver = engine.computeStyleVector(VoiceProfile(), Situation.AUTORIDAD_ALERTA, 9999)
        assertEquals(256, vNeg.size)
        assertEquals(256, vOver.size)
        assertTrue(vNeg.all { it.isFinite() })
        assertTrue(vOver.all { it.isFinite() })
    }
}
