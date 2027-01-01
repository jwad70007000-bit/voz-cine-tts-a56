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
        for (mode in VoiceMode.entries) {
            val pitches = Situation.entries.map { RenderPlan.of(VoiceProfile(mode = mode), it).pitch }
            val ratio = pitches.max() / pitches.min()
            assertTrue("Mode $mode exceeded 2% pitch diff: $ratio ($pitches)", ratio <= 1.022f)
            assertTrue("Mode $mode dropped >5% below original: ${pitches.min()}", pitches.min() >= 0.95f)
        }
    }

    @Test
    fun deeperVoiceKeepsTheSameSpeed() {
        for (m in listOf(0f, 0.5f, 1f)) {
            val profile = VoiceProfile(mode = VoiceMode.AUTO, maturity = m)
            val plan = RenderPlan.of(profile, Situation.PROFESIONAL_CLARA)
            assertEquals(1f / profile.speedFactor, plan.lengthScale / plan.pitch, 1e-3f)
        }
    }

    @Test
    fun deleiteDefaultsAndParagraphDeclination() {
        val profile = VoiceProfile()
        assertEquals(VoiceMode.DELEITE, profile.mode)
        val first = RenderPlan.of(profile, Situation.DELEITE_LECTURA, sentenceIndexInParagraph = 0, sentencesInParagraph = 4)
        val last = RenderPlan.of(profile, Situation.DELEITE_LECTURA, sentenceIndexInParagraph = 3, sentencesInParagraph = 4)
        assertEquals(4, first.takes)
        assertEquals(0f, first.ambienceMix, 1e-6f)
        assertTrue("noiseW must stay in 0.45..0.60: ${first.noiseW}", first.noiseW in 0.45f..0.60f)
        assertTrue("Velvet cut capped at -1.0 dB: ${first.velvetCutDb}", first.velvetCutDb in -1.0f..-0.1f)
        assertTrue("Mud cut must tame 300-500 Hz boxiness: ${first.mudCutDb}", first.mudCutDb <= -2.0f)
        assertTrue("Pitch should decline gently across paragraph: ${first.pitch} > ${last.pitch}", first.pitch > last.pitch)
        assertEquals("Declarative must not force negative end drop", 0f, first.endPitchShift, 1e-6f)
        val nextPara = RenderPlan.of(profile, Situation.DELEITE_LECTURA, sentenceIndexInParagraph = 0, sentencesInParagraph = 3)
        assertTrue("New paragraph resets pitch above end of previous", nextPara.pitch > last.pitch)
        assertTrue("Transition jump must stay <= 2%", nextPara.pitch / last.pitch <= 1.02f)
    }

    @Test
    fun allModesAreDryAndBounded() {
        for (mode in VoiceMode.entries) {
            for (sit in Situation.entries) {
                val plan = RenderPlan.of(VoiceProfile(mode = mode), sit)
                assertEquals("Ambience must be 0 in $mode/$sit", 0f, plan.ambienceMix, 1e-6f)
                assertTrue("noiseW out of 0.45..0.60 in $mode/$sit: ${plan.noiseW}", plan.noiseW in 0.45f..0.60f)
                assertTrue("velvetCutDb below -1.0 dB in $mode/$sit: ${plan.velvetCutDb}", plan.velvetCutDb >= -1.0f)
                assertTrue("pitch below 0.95 in $mode/$sit: ${plan.pitch}", plan.pitch >= 0.95f)
            }
        }
    }

    @Test
    fun situationalCadenceContoursDifferentiateQuestionFromDeclarative() {
        val auto = VoiceProfile(mode = VoiceMode.AUTO)
        val q = RenderPlan.of(auto, Situation.PREGUNTA_DINAMICA)
        val auth = RenderPlan.of(auto, Situation.AUTORIDAD_ALERTA)
        val cine = RenderPlan.of(auto, Situation.CINE_NARRACION)
        val calm = RenderPlan.of(auto, Situation.SERENA_CALMA)

        assertTrue("Question contour must rise: ${q.endPitchShift}", q.endPitchShift > 0f)
        assertEquals("Authority must not force pitch crash", 0f, auth.endPitchShift, 1e-6f)
        assertEquals("Cinema must not force pitch crash", 0f, cine.endPitchShift, 1e-6f)
        assertTrue("Calm presence must be softer than authority", calm.presenceDb < auth.presenceDb)
    }

    @Test
    fun masterAddsSafetyMarginNeverClipsAndSurvivesSilence() {
        val sampleRate = 22050
        for (mode in listOf(VoiceMode.DELEITE, VoiceMode.AUTO)) {
            for (sit in Situation.entries) {
                val plan = RenderPlan.of(VoiceProfile(mode = mode), sit, focusPositions = listOf(0.45f))
                val loud = FloatArray(sampleRate) { (1.5 * sin(2 * PI * 200 * it / sampleRate)).toFloat() }
                val out = CinemaMaster.process(loud, sampleRate, plan)
                assertTrue("Non-finite or clipped output for $mode/$sit", out.all { it.isFinite() && abs(it) < 1f })
                val expectedMin = (sampleRate / plan.pitch).toInt() + (0.100f * sampleRate).toInt()
                assertTrue("Expected >=100 ms total safety margin for $mode/$sit: ${out.size} vs $expectedMin", out.size >= expectedMin)
                assertTrue("Silence must stay zero for $mode/$sit", CinemaMaster.process(FloatArray(1000), sampleRate, plan).all { it == 0f })
            }
        }
        assertEquals(0, CinemaMaster.process(FloatArray(0), sampleRate, RenderPlan.of(VoiceProfile(), Situation.DELEITE_LECTURA)).size)
    }

    @Test
    fun encodesPhonemesWithPadding() {
        val ids = mapOf('^' to longArrayOf(1), '_' to longArrayOf(0), '$' to longArrayOf(2), 'a' to longArrayOf(14))
        assertNotNull(PiperInput.encode("a", ids))
        assertArrayEquals(longArrayOf(1, 0, 14, 0, 2), PiperInput.encode("a", ids))
        assertNull(PiperInput.encode("...", ids))
    }
}
