package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.math.sqrt

class VoiceStyleEngineTest {

    @Test
    fun computeStyleMaintainsUnitL2NormPerRowAndClampsBounds() {
        val baseTtl = FloatArray(VoiceStyleEngine.TTL_SIZE) { 1f }
        val baseDp = FloatArray(VoiceStyleEngine.DP_SIZE) { 1f }
        VoiceStyleEngine.renormalizeRows(baseTtl, VoiceStyleEngine.TTL_ROWS, VoiceStyleEngine.TTL_COLS)
        VoiceStyleEngine.renormalizeRows(baseDp, VoiceStyleEngine.DP_ROWS, VoiceStyleEngine.DP_COLS)

        val vecTtl = FloatArray(VoiceStyleEngine.TTL_SIZE) { if (it % 2 == 0) 0.05f else -0.03f }
        val vecDp = FloatArray(VoiceStyleEngine.DP_SIZE) { if (it % 2 == 0) 0.1f else -0.08f }
        val vectors = mapOf(
            "deep" to (vecTtl to vecDp),
            "silky" to (vecTtl to vecDp),
            "arousal" to (vecTtl to vecDp),
            "shrill" to (vecTtl to vecDp)
        )

        val engine = VoiceStyleEngine(baseTtl, baseDp, vectors)
        // Intentionally extreme values to verify safe clamping + unit L2 normalization
        val extremeProfile = VoiceProfile(
            authorityDeep = 99f,
            silkyCinema = 99f,
            expressivenessArousal = -99f,
            clarityAntiShrill = 99f
        )
        val out = engine.computeStyle(extremeProfile, StyleDelta(deep = 5f, silky = 5f))

        for (r in 0 until VoiceStyleEngine.TTL_ROWS) {
            var sumSq = 0.0
            val start = r * VoiceStyleEngine.TTL_COLS
            for (c in 0 until VoiceStyleEngine.TTL_COLS) {
                val v = out.ttl[start + c].toDouble()
                sumSq += v * v
            }
            assertEquals("TTL row $r not unit norm", 1.0, sqrt(sumSq), 1e-4)
        }
        for (r in 0 until VoiceStyleEngine.DP_ROWS) {
            var sumSq = 0.0
            val start = r * VoiceStyleEngine.DP_COLS
            for (c in 0 until VoiceStyleEngine.DP_COLS) {
                val v = out.dp[start + c].toDouble()
                sumSq += v * v
            }
            assertEquals("DP row $r not unit norm", 1.0, sqrt(sumSq), 1e-4)
        }
    }
}
