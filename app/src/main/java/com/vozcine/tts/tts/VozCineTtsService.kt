package com.vozcine.tts.tts

import android.media.AudioFormat
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import android.speech.tts.Voice
import android.util.Log
import com.vozcine.tts.engine.CastellanoEngine
import com.vozcine.tts.engine.PausePlanner
import com.vozcine.tts.engine.SituationalProsodyAnalyzer
import com.vozcine.tts.engine.SpanishTextNormalizer
import com.vozcine.tts.engine.VoiceMode
import kotlinx.coroutines.runBlocking
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.min

/**
 * Official Android Text-to-Speech system service exposing Valeria Cine (Castilian Spanish es-ES).
 * Locutora española real (Sharvard es_ES) con distinción c/z comprobada en el audio.
 */
class VozCineTtsService : TextToSpeechService() {

    private lateinit var engine: CastellanoEngine
    private val stopped = AtomicBoolean(false)

    private val esLocale = Locale("es", "ES")

    override fun onCreate() {
        super.onCreate()
        engine = CastellanoEngine.getInstance(applicationContext)
        Thread {
            try {
                runBlocking { engine.ensureInitialized() }
            } catch (e: Exception) {
                Log.e(TAG, "Warm-up failed", e)
            }
        }.apply { isDaemon = true; start() }
    }

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int {
        val l = lang?.lowercase(Locale.ROOT).orEmpty()
        val c = country?.uppercase(Locale.ROOT).orEmpty()
        return when {
            l == "spa" || l == "es" -> {
                if (c == "ESP" || c == "ES" || c.isEmpty()) {
                    TextToSpeech.LANG_COUNTRY_AVAILABLE
                } else {
                    TextToSpeech.LANG_AVAILABLE
                }
            }
            else -> TextToSpeech.LANG_NOT_SUPPORTED
        }
    }

    override fun onGetLanguage(): Array<String> = arrayOf("spa", "ESP", "")

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        val availability = onIsLanguageAvailable(lang, country, variant)
        if (availability != TextToSpeech.LANG_NOT_SUPPORTED) {
            try {
                runBlocking { engine.ensureInitialized() }
            } catch (e: Exception) {
                Log.e(TAG, "Failed loading engine on onLoadLanguage", e)
                return TextToSpeech.LANG_MISSING_DATA
            }
        }
        return availability
    }

    override fun onGetVoices(): List<Voice> {
        val features = setOf("embeddedTts")
        return listOf(
            Voice(VOICE_DELEITE, esLocale, Voice.QUALITY_VERY_HIGH, Voice.LATENCY_NORMAL, false, features),
            Voice(VOICE_CINE, esLocale, Voice.QUALITY_VERY_HIGH, Voice.LATENCY_NORMAL, false, features),
            Voice(VOICE_AUTORIDAD, esLocale, Voice.QUALITY_VERY_HIGH, Voice.LATENCY_NORMAL, false, features),
            Voice(VOICE_SERENA, esLocale, Voice.QUALITY_VERY_HIGH, Voice.LATENCY_NORMAL, false, features)
        )
    }

    override fun onGetDefaultVoiceNameFor(lang: String?, country: String?, variant: String?): String {
        return VOICE_DELEITE
    }

    override fun onIsValidVoiceName(voiceName: String?): Int {
        return when (voiceName) {
            VOICE_DELEITE, VOICE_CINE, VOICE_AUTORIDAD, VOICE_SERENA -> TextToSpeech.SUCCESS
            else -> TextToSpeech.ERROR
        }
    }

    override fun onLoadVoice(voiceName: String?): Int {
        return if (onIsValidVoiceName(voiceName) == TextToSpeech.SUCCESS) {
            try {
                runBlocking { engine.ensureInitialized() }
                TextToSpeech.SUCCESS
            } catch (e: Exception) {
                Log.e(TAG, "onLoadVoice failed", e)
                TextToSpeech.ERROR
            }
        } else {
            TextToSpeech.ERROR
        }
    }

    override fun onStop() {
        stopped.set(true)
    }

    override fun onSynthesizeText(request: SynthesisRequest?, callback: SynthesisCallback?) {
        if (callback == null) return
        stopped.set(false)

        val text = request?.charSequenceText?.toString().orEmpty().trim()
        if (text.isEmpty()) {
            callback.start(CastellanoEngine.SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1)
            callback.done()
            return
        }

        val profile = VoiceSettingsStore.load(applicationContext)
        val effectiveMode = when (request?.voiceName) {
            VOICE_DELEITE -> VoiceMode.DELEITE
            VOICE_AUTORIDAD -> VoiceMode.AUTORIDAD
            VOICE_SERENA -> VoiceMode.SERENA
            VOICE_CINE -> VoiceMode.CINE
            else -> profile.mode
        }

        val androidRate = ((request?.speechRate ?: 100).coerceIn(50, 250)) / 100f
        val androidPitch = ((request?.pitch ?: 100).coerceIn(50, 200)) / 100f
        val chunks = SpanishTextNormalizer.splitIntoReadingChunks(
            rawText = text,
            deleiteClauseSplit = effectiveMode == VoiceMode.DELEITE
        )
        if (chunks.isEmpty()) {
            callback.start(CastellanoEngine.SAMPLE_RATE, AudioFormat.ENCODING_PCM_16BIT, 1)
            callback.done()
            return
        }

        var started = false
        try {
            runBlocking {
                engine.ensureInitialized()
                val sr = engine.sampleRate
                callback.start(sr, AudioFormat.ENCODING_PCM_16BIT, 1)
                started = true

                val maxChunkBytes = callback.maxBufferSize.coerceAtLeast(4096)

                for ((index, chunk) in chunks.withIndex()) {
                    if (stopped.get()) break
                    val situation = SituationalProsodyAnalyzer.analyze(chunk.text, effectiveMode)
                    val out = engine.synthesizeChunk(
                        text = chunk.text,
                        profile = profile.copy(mode = effectiveMode),
                        situation = situation,
                        externalRateMultiplier = androidRate,
                        externalPitchMultiplier = androidPitch,
                        sentenceIndexInParagraph = chunk.sentenceIndexInParagraph,
                        sentencesInParagraph = chunk.sentencesInParagraph,
                        isCancelled = { stopped.get() }
                    ) ?: break

                    streamBytes(out.pcm16, maxChunkBytes, callback)
                    val pauseMs = PausePlanner.pauseMs(chunk, index, situation, effectiveMode, androidRate)
                    if (pauseMs > 0 && !stopped.get()) {
                        streamBytes(ByteArray((sr * pauseMs / 1000f).toInt() * 2), maxChunkBytes, callback)
                    }
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Synthesis error", e)
            if (!started) {
                callback.error(TextToSpeech.ERROR_SYNTHESIS)
                return
            }
        } finally {
            if (started) {
                callback.done()
            }
        }
    }

    private fun streamBytes(data: ByteArray, maxBufferSize: Int, callback: SynthesisCallback) {
        var offset = 0
        while (offset < data.size && !stopped.get()) {
            val bytesToWrite = min(maxBufferSize, data.size - offset)
            val result = callback.audioAvailable(data, offset, bytesToWrite)
            if (result != TextToSpeech.SUCCESS) break
            offset += bytesToWrite
        }
    }

    companion object {
        private const val TAG = "VozCineTtsService"
        const val VOICE_DELEITE = "es-ES-valeria-deleite"
        const val VOICE_CINE = "es-ES-valeria-cine"
        const val VOICE_AUTORIDAD = "es-ES-valeria-autoridad"
        const val VOICE_SERENA = "es-ES-valeria-serena"
    }
}
