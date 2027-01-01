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
        assertEquals(3, first.takes)
        assertEquals(0f, first.ambienceMix, 1e-6f)
        assertTrue("Velvet cut should be negative", first.velvetCutDb < 0f)
        assertTrue("Pitch should decline across paragraph: ${first.pitch} > ${last.pitch}", first.pitch > last.pitch)
        assertTrue("Phrase ending should settle", first.endPitchShift < 0f)
        // Next paragraph resets pitch back up
        val nextPara = RenderPlan.of(profile, Situation.DELEITE_LECTURA, sentenceIndexInParagraph = 0, sentencesInParagraph = 3)
        assertTrue("New paragraph resets pitch above end of previous", nextPara.pitch > last.pitch)
    }

    @Test
    fun situationalCadenceContoursDifferentiateQuestionFromAuthorityAndCinema() {
        val auto = VoiceProfile(mode = VoiceMode.AUTO)
        val q = RenderPlan.of(auto, Situation.PREGUNTA_DINAMICA)
        val auth = RenderPlan.of(auto, Situation.AUTORIDAD_ALERTA)
        val cine = RenderPlan.of(auto, Situation.CINE_NARRACION)
        val calm = RenderPlan.of(auto, Situation.SERENA_CALMA)

        assertTrue("Question contour must rise: ${q.endPitchShift}", q.endPitchShift > 0f)
        assertTrue("Authority contour must settle: ${auth.endPitchShift}", auth.endPitchShift < 0f)
        assertTrue("Cinema contour must settle: ${cine.endPitchShift}", cine.endPitchShift < 0f)
        assertTrue("Calm presence must be softer than authority", calm.presenceDb < auth.presenceDb)
        assertTrue("Cinema ambience must exceed professional dry", cine.ambienceMix > RenderPlan.of(auto, Situation.PROFESIONAL_CLARA).ambienceMix)
    }

    @Test
    fun masterNeverClipsAndSurvivesSilenceWithContourAndAmbience() {
        for (mode in listOf(VoiceMode.DELEITE, VoiceMode.AUTO)) {
            for (sit in Situation.entries) {
                val plan = RenderPlan.of(VoiceProfile(mode = mode), sit)
                val loud = FloatArray(22050) { (1.5 * sin(2 * PI * 200 * it / 22050)).toFloat() }
                val out = CinemaMaster.process(loud, 22050, plan)
                assertTrue("Non-finite or clipped output for $mode/$sit", out.all { it.isFinite() && abs(it) < 1f })
                assertTrue("Silence must stay zero for $mode/$sit", CinemaMaster.process(FloatArray(1000), 22050, plan).all { it == 0f })
            }
        }
        assertEquals(0, CinemaMaster.process(FloatArray(0), 22050, RenderPlan.of(VoiceProfile(), Situation.DELEITE_LECTURA)).size)
    }

    @Test
    fun encodesPhonemesWithPadding() {
        val ids = mapOf('^' to longArrayOf(1), '_' to longArrayOf(0), '$' to longArrayOf(2), 'a' to longArrayOf(14))
        assertNotNull(PiperInput.encode("a", ids))
        assertArrayEquals(longArrayOf(1, 0, 14, 0, 2), PiperInput.encode("a", ids))
        assertNull(PiperInput.encode("...", ids))
    }
}
