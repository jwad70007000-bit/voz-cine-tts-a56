package com.vozcine.tts.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class SituationalProsodyAnalyzerTest {

    @Test
    fun detectsAuthorityAndAlerts() {
        assertEquals(
            Situation.AUTORIDAD_ALERTA,
            SituationalProsodyAnalyzer.detectSituation("¡Atención! Batería baja en el dispositivo.")
        )
        assertEquals(
            Situation.AUTORIDAD_ALERTA,
            SituationalProsodyAnalyzer.detectSituation("Aviso importante para el usuario.")
        )
    }

    @Test
    fun detectsDynamicQuestions() {
        assertEquals(
            Situation.PREGUNTA_DINAMICA,
            SituationalProsodyAnalyzer.detectSituation("¿Quieres reproducir la siguiente canción?")
        )
    }

    @Test
    fun detectsCalmSituation() {
        assertEquals(
            Situation.SERENA_CALMA,
            SituationalProsodyAnalyzer.detectSituation("Respira despacio y descansa, buenas noches.")
        )
    }

    @Test
    fun detectsCinematicNarration() {
        assertEquals(
            Situation.CINE_NARRACION,
            SituationalProsodyAnalyzer.detectSituation(
                "En la quietud de la madrugada, una sola decisión puede cambiar el destino de toda una ciudad y de quienes la habitan."
            )
        )
    }

    @Test
    fun detectsProfessionalClearDefault() {
        assertEquals(
            Situation.PROFESIONAL_CLARA,
            SituationalProsodyAnalyzer.detectSituation("Tienes dos mensajes nuevos.")
        )
    }

    @Test
    fun respectsManualFixedModeOverride() {
        assertEquals(
            Situation.SERENA_CALMA,
            SituationalProsodyAnalyzer.analyze("¡Atención urgente!", VoiceMode.SERENA)
        )
    }

    @Test
    fun deleiteRoutesStatementsQuestionsAndExclamations() {
        assertEquals(
            Situation.DELEITE_LECTURA,
            SituationalProsodyAnalyzer.analyze("La tarde caía despacio sobre la plaza.", VoiceMode.DELEITE)
        )
        assertEquals(
            Situation.PREGUNTA_DINAMICA,
            SituationalProsodyAnalyzer.analyze("¿Escuchaste el viento?", VoiceMode.DELEITE)
        )
        assertEquals(
            Situation.AUTORIDAD_ALERTA,
            SituationalProsodyAnalyzer.analyze("¡Qué sorpresa!", VoiceMode.DELEITE)
        )
    }
}
