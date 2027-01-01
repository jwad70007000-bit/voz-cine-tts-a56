package com.vozcine.tts.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * Motor sin conexión con una locutora española real (corpus Sharvard, es_ES, voz F).
 *
 * Por qué esta voz: se midió la diferencia entre «s» y «z» en 12 pares (casa/caza, coser/cocer…).
 * Kokoro `ef_dora` no las distingue al hablar español (0-1 dB); esta voz sí (unos 10 dB, 12 de 12).
 */
class CastellanoEngine(private val context: Context) {

    class SynthesisOutput(
        val pcm16: ByteArray,
        val samples: Int,
        val durationSec: Float,
        val elapsedMs: Long
    )

    private val lock = Mutex()

    @Volatile
    var isReady: Boolean = false
        private set

    val sampleRate: Int = SAMPLE_RATE

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var ids: Map<Char, LongArray> = emptyMap()

    suspend fun ensureInitialized(onStatus: ((String) -> Unit)? = null) {
        if (isReady) return
        lock.withLock {
            if (isReady) return
            onStatus?.invoke("Cargando diccionario castellano…")
            CastilianPhonemizer.loadLexicon(context.assets.open("castellano/diccionario.bin"))

            val config = JSONObject(
                context.assets.open("castellano/voz.json").bufferedReader(Charsets.UTF_8).use { it.readText() }
            )
            val idMap = config.getJSONObject("phoneme_id_map")
            val map = HashMap<Char, LongArray>(idMap.length())
            for (key in idMap.keys()) {
                if (key.length != 1) continue
                val arr = idMap.getJSONArray(key)
                map[key[0]] = LongArray(arr.length()) { arr.getLong(it) }
            }
            ids = map

            onStatus?.invoke("Preparando la voz… (solo tarda la primera vez)")
            val model = extractModel()
            val ortEnv = OrtEnvironment.getEnvironment()
            OrtSession.SessionOptions().use { opts ->
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.setIntraOpNumThreads(4)
                opts.setInterOpNumThreads(1)
                session = ortEnv.createSession(model.absolutePath, opts)
            }
            env = ortEnv
            isReady = true
            Log.i(TAG, "Voz lista (${CastilianPhonemizer.lexiconSize} palabras en el diccionario)")
        }
    }

    private fun extractModel(): File {
        val dir = File(context.filesDir, "castellano_v3").apply { mkdirs() }
        val dest = File(dir, "voz.onnx")
        val expected = context.assets.openFd("castellano/voz.onnx").use { it.length }
        if (dest.exists() && dest.length() == expected) return dest
        val tmp = File(dir, "voz.onnx.tmp")
        context.assets.open("castellano/voz.onnx").use { input ->
            tmp.outputStream().use { input.copyTo(it, 256 * 1024) }
        }
        dest.delete()
        check(tmp.renameTo(dest)) { "No se pudo guardar la voz en el teléfono" }
        return dest
    }

    suspend fun synthesizeChunk(
        text: String,
        profile: VoiceProfile,
        situation: Situation,
        externalRateMultiplier: Float = 1f,
        externalPitchMultiplier: Float = 1f,
        sentenceIndexInParagraph: Int = 0,
        sentencesInParagraph: Int = 1,
        isCancelled: () -> Boolean = { false }
    ): SynthesisOutput? {
        ensureInitialized()
        if (isCancelled()) return null
        val phonemes = CastilianPhonemizer.phonemize(text)
        val input = PiperInput.encode(phonemes, ids)
            ?: return SynthesisOutput(ByteArray(0), 0, 0f, 0L)
        val phonemeCount = phonemes.count { !it.isWhitespace() && it !in ",.;:!?…" }
        val phraseProsody = SituationalProsodyAnalyzer.analyzePhrase(text)

        return lock.withLock {
            if (isCancelled()) return@withLock null
            val ortEnv = env ?: return@withLock null
            val ortSession = session ?: return@withLock null
            val t0 = System.nanoTime()
            val base = RenderPlan.of(
                profile = profile,
                situation = situation,
                externalRate = externalRateMultiplier,
                sentenceIndexInParagraph = sentenceIndexInParagraph,
                sentencesInParagraph = sentencesInParagraph,
                focusPositions = phraseProsody.focusPositions,
                phraseProsody = phraseProsody
            )
            // El tono externo va a TD-PSOLA y la velocidad externa a WSOLA; lengthScale permanece natural
            val p = (base.pitch * externalPitchMultiplier).coerceIn(0.6f, 1.6f)
            val plan = base.copy(pitch = p)

            val opened = ArrayList<OnnxTensor>(4)
            fun track(t: OnnxTensor): OnnxTensor = t.also { opened.add(it) }
            try {
                val inputs = mapOf(
                    "input" to track(OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(input), longArrayOf(1L, input.size.toLong()))),
                    "input_lengths" to track(OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(longArrayOf(input.size.toLong())), longArrayOf(1L))),
                    "scales" to track(
                        OnnxTensor.createTensor(
                            ortEnv,
                            FloatBuffer.wrap(floatArrayOf(plan.noiseScale, plan.lengthScale, plan.noiseW)),
                            longArrayOf(3L)
                        )
                    ),
                    "sid" to track(OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(longArrayOf(SPEAKER_FEMALE)), longArrayOf(1L)))
                )
                val numTakes = plan.takes.coerceIn(1, 5)
                var bestRaw: FloatArray? = null
                var bestScore = Float.NEGATIVE_INFINITY
                for (take in 0 until numTakes) {
                    if (isCancelled()) return@withLock null
                    val raw = ortSession.run(inputs).use { result ->
                        val buf = (result.get(0) as OnnxTensor).floatBuffer
                        FloatArray(buf.remaining()).also { buf.get(it) }
                    }
                    if (numTakes == 1) {
                        bestRaw = raw
                    } else {
                        val sc = TakeScorer.score(
                            raw = raw,
                            sampleRate = SAMPLE_RATE,
                            phonemeCount = phonemeCount,
                            targetPitch = plan.pitch,
                            lengthScale = plan.lengthScale
                        )
                        if (sc > bestScore || bestRaw == null) {
                            bestScore = sc
                            bestRaw = raw
                        }
                    }
                }
                if (isCancelled()) return@withLock null
                val audio = CinemaMaster.process(bestRaw ?: FloatArray(0), SAMPLE_RATE, plan)
                SynthesisOutput(
                    pcm16 = toPcm16(audio),
                    samples = audio.size,
                    durationSec = audio.size.toFloat() / SAMPLE_RATE,
                    elapsedMs = (System.nanoTime() - t0) / 1_000_000L
                )
            } finally {
                opened.forEach { it.close() }
            }
        }
    }

    private fun toPcm16(x: FloatArray): ByteArray {
        val bb = ByteBuffer.allocate(x.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (v in x) bb.putShort(((if (v.isFinite()) v else 0f) * 32767f).toInt().coerceIn(-32768, 32767).toShort())
        return bb.array()
    }

    companion object {
        private const val TAG = "CastellanoEngine"
        const val SAMPLE_RATE = 22050
        private const val SPEAKER_FEMALE = 1L

        @Volatile
        private var instance: CastellanoEngine? = null

        fun getInstance(context: Context): CastellanoEngine =
            instance ?: synchronized(this) {
                instance ?: CastellanoEngine(context.applicationContext).also { instance = it }
            }
    }
}
