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
import kotlin.math.tanh

/**
 * 100% offline Kokoro-82M v1.0 ONNX Castilian Spanish (es-ES) synthesis engine (24 kHz).
 *
 * Uses [CastilianPhonemizer] to feed explicit Peninsular Spanish IPA tokens (`/θ/` for c/z,
 * `/s/` for s, `/x/` for j/ge/gi, `/ʎ/` for ll, `/ɲ/` for ñ, `/ʧ/` for ch) directly into
 * Kokoro-82M anchored on `ef_dora` blended with cinema/authority companion voices.
 */
class KokoroCastilianEngine(private val context: Context) {

    data class SynthesisOutput(
        val pcm16: ByteArray,
        val samples: Int,
        val sampleRate: Int,
        val durationSec: Float,
        val elapsedMs: Long,
        val ipaPreview: String
    )

    private val lock = Mutex()

    @Volatile
    var isReady: Boolean = false
        private set

    val sampleRate: Int = SAMPLE_RATE

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var vocab: Map<Char, Long> = emptyMap()
    private lateinit var styleEngine: VoiceStyleEngine

    suspend fun ensureInitialized(onStatus: ((String) -> Unit)? = null) {
        if (isReady) return
        lock.withLock {
            if (isReady) return
            onStatus?.invoke("Preparando motor Kokoro Castellano (es-ES)…")
            val dir = extractAssetsIfNeeded()

            onStatus?.invoke("Cargando vocabulario IPA y voces…")
            val tokJson = JSONObject(File(dir, "tokenizer.json").readText(Charsets.UTF_8))
            val vocabObj = tokJson.getJSONObject("model").getJSONObject("vocab")
            val map = HashMap<Char, Long>(vocabObj.length())
            val keys = vocabObj.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                if (key.length == 1) {
                    map[key[0]] = vocabObj.getLong(key)
                }
            }
            vocab = map
            styleEngine = VoiceStyleEngine.fromAssets(context.assets)

            onStatus?.invoke("Inicializando Kokoro-82M ONNX…")
            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(4)
                setInterOpNumThreads(1)
            }
            session = ortEnv.createSession(File(dir, "model_quantized.onnx").absolutePath, opts)
            env = ortEnv
            opts.close()

            isReady = true
            onStatus?.invoke("Lista · Castellano (es-ES · c/z θ) · 24 kHz")
            Log.i(TAG, "Kokoro-82M Castilian engine ready (vocab=${vocab.size}, sr=$sampleRate)")
        }
    }

    private fun extractAssetsIfNeeded(): File {
        val dir = File(context.filesDir, "kokoro_v2")
        val marker = File(dir, ".ready")
        val files = listOf("model_quantized.onnx", "tokenizer.json")
        if (marker.exists() && files.all { File(dir, it).exists() && File(dir, it).length() > 0L }) {
            return dir
        }
        dir.mkdirs()
        for (name in files) {
            val dest = File(dir, name)
            val tmp = File(dir, "$name.tmp")
            context.assets.open("kokoro/$name").use { input ->
                tmp.outputStream().use { output ->
                    input.copyTo(output, bufferSize = 256 * 1024)
                }
            }
            if (dest.exists()) dest.delete()
            tmp.renameTo(dest)
        }
        marker.writeText("ok")
        return dir
    }

    suspend fun synthesizeChunk(
        text: String,
        profile: VoiceProfile,
        situation: Situation,
        externalRateMultiplier: Float = 1.0f,
        isCancelled: () -> Boolean = { false }
    ): SynthesisOutput? {
        ensureInitialized()
        if (isCancelled()) return null

        val ipa = CastilianPhonemizer.phonemize(text)
        if (ipa.isEmpty()) return null

        val tokenList = ArrayList<Long>(ipa.length)
        for (ch in ipa) {
            val id = vocab[ch]
            if (id != null) {
                tokenList.add(id)
                if (tokenList.size >= VoiceStyleEngine.MAX_TOKENS) break
            }
        }
        if (tokenList.isEmpty()) return null

        return lock.withLock {
            if (isCancelled()) return@withLock null
            val t0 = System.nanoTime()

            val ortEnv = env ?: return@withLock null
            val ortSess = session ?: return@withLock null

            // Kokoro expects leading & trailing padding token 0
            val inputIds = LongArray(tokenList.size + 2)
            inputIds[0] = 0L
            for (i in tokenList.indices) {
                inputIds[i + 1] = tokenList[i]
            }
            inputIds[inputIds.lastIndex] = 0L

            val styleVec = styleEngine.computeStyleVector(profile, situation, tokenList.size)
            val effectiveSpeed = (profile.speedFactor * situation.speedMultiplier * externalRateMultiplier)
                .coerceIn(0.65f, 1.85f)

            var idsTensor: OnnxTensor? = null
            var styleTensor: OnnxTensor? = null
            var speedTensor: OnnxTensor? = null
            var result: OrtSession.Result? = null
            try {
                idsTensor = OnnxTensor.createTensor(
                    ortEnv,
                    LongBuffer.wrap(inputIds),
                    longArrayOf(1L, inputIds.size.toLong())
                )
                styleTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(styleVec),
                    longArrayOf(1L, VoiceStyleEngine.STYLE_DIM.toLong())
                )
                speedTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(floatArrayOf(effectiveSpeed)),
                    longArrayOf(1L)
                )

                result = ortSess.run(
                    mapOf(
                        "input_ids" to idsTensor,
                        "style" to styleTensor,
                        "speed" to speedTensor
                    )
                )
                if (isCancelled()) return@withLock null

                val wavTensor = result.get(0) as OnnxTensor
                val wavBuf = wavTensor.floatBuffer
                val totalSamples = wavBuf.remaining()
                val wav = FloatArray(totalSamples)
                wavBuf.get(wav)

                val pcm16 = floatToPcm16Le(wav)
                val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
                SynthesisOutput(
                    pcm16 = pcm16,
                    samples = totalSamples,
                    sampleRate = SAMPLE_RATE,
                    durationSec = totalSamples.toFloat() / SAMPLE_RATE.toFloat(),
                    elapsedMs = elapsedMs,
                    ipaPreview = ipa
                )
            } finally {
                result?.close()
                speedTensor?.close()
                styleTensor?.close()
                idsTensor?.close()
            }
        }
    }

    private fun floatToPcm16Le(wav: FloatArray): ByteArray {
        val out = ByteArray(wav.size * 2)
        val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        for (sample in wav) {
            val safe = if (sample.isFinite()) sample else 0f
            val clipped = if (safe > 0.98f || safe < -0.98f) tanh(safe.toDouble()).toFloat() else safe
            val s = (clipped * 32767f).toInt().coerceIn(-32768, 32767).toShort()
            bb.putShort(s)
        }
        return out
    }

    companion object {
        private const val TAG = "KokoroCastilianEngine"
        const val SAMPLE_RATE = 24000

        @Volatile
        private var instance: KokoroCastilianEngine? = null

        fun getInstance(context: Context): KokoroCastilianEngine {
            return instance ?: synchronized(this) {
                instance ?: KokoroCastilianEngine(context.applicationContext).also { instance = it }
            }
        }
    }
}
