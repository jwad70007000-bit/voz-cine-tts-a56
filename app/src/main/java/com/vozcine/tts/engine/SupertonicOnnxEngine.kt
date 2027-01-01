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
import java.util.Random
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * 100% offline Supertonic-3 (int8 ONNX, 44.1 kHz) synthesis engine tailored for ARM64 Android.
 *
 * Extracts model files once from APK assets to filesDir/models_v1/ so ONNX Runtime can load
 * them directly from disk via memory mapping with minimal heap usage.
 */
class SupertonicOnnxEngine(private val context: Context) {

    data class SynthesisOutput(
        val pcm16: ByteArray,
        val samples: Int,
        val sampleRate: Int,
        val durationSec: Float,
        val elapsedMs: Long
    )

    private val lock = Mutex()

    @Volatile
    var isReady: Boolean = false
        private set

    var sampleRate: Int = 44100
        private set
    private var baseChunkSize: Int = 512
    private var chunkCompressFactor: Int = 6
    private var latentDim: Int = 24

    private var env: OrtEnvironment? = null
    private var dpSession: OrtSession? = null
    private var textEncSession: OrtSession? = null
    private var vectorEstSession: OrtSession? = null
    private var vocoderSession: OrtSession? = null

    private lateinit var unicodeIndexer: IntArray
    private lateinit var styleEngine: VoiceStyleEngine

    private val modelFiles = listOf(
        "duration_predictor.int8.onnx",
        "text_encoder.int8.onnx",
        "vector_estimator.int8.onnx",
        "vocoder.int8.onnx",
        "tts.json",
        "unicode_indexer.bin"
    )

    suspend fun ensureInitialized(onStatus: ((String) -> Unit)? = null) {
        if (isReady) return
        lock.withLock {
            if (isReady) return
            onStatus?.invoke("Preparando modelo de voz sin conexión…")
            val modelsDir = extractModelsIfNeeded()

            onStatus?.invoke("Cargando configuración de Valeria Cine…")
            val cfgJson = JSONObject(File(modelsDir, "tts.json").readText(Charsets.UTF_8))
            sampleRate = cfgJson.getJSONObject("ae").getInt("sample_rate")
            baseChunkSize = cfgJson.getJSONObject("ae").getInt("base_chunk_size")
            val ttlCfg = cfgJson.getJSONObject("ttl")
            chunkCompressFactor = ttlCfg.getInt("chunk_compress_factor")
            latentDim = ttlCfg.getInt("latent_dim")

            val idxBytes = File(modelsDir, "unicode_indexer.bin").readBytes()
            val idxBuf = ByteBuffer.wrap(idxBytes).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer()
            unicodeIndexer = IntArray(idxBuf.remaining())
            idxBuf.get(unicodeIndexer)

            styleEngine = VoiceStyleEngine.fromAssets(context.assets)

            onStatus?.invoke("Inicializando motor neuronal ONNX…")
            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(4)
                setInterOpNumThreads(1)
            }

            dpSession = ortEnv.createSession(File(modelsDir, "duration_predictor.int8.onnx").absolutePath, opts)
            textEncSession = ortEnv.createSession(File(modelsDir, "text_encoder.int8.onnx").absolutePath, opts)
            vectorEstSession = ortEnv.createSession(File(modelsDir, "vector_estimator.int8.onnx").absolutePath, opts)
            vocoderSession = ortEnv.createSession(File(modelsDir, "vocoder.int8.onnx").absolutePath, opts)
            env = ortEnv
            opts.close()

            isReady = true
            onStatus?.invoke("Lista (100% offline · 44,1 kHz)")
            Log.i(TAG, "Supertonic-3 engine ready (sr=$sampleRate, ccf=$chunkCompressFactor, ldim=$latentDim)")
        }
    }

    private fun extractModelsIfNeeded(): File {
        val dir = File(context.filesDir, "models_v1")
        val marker = File(dir, ".ready")
        if (marker.exists() && modelFiles.all { File(dir, it).exists() && File(dir, it).length() > 0L }) {
            return dir
        }
        dir.mkdirs()
        for (name in modelFiles) {
            val dest = File(dir, name)
            val tmp = File(dir, "$name.tmp")
            context.assets.open("models/$name").use { input ->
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

    /**
     * Synthesizes a single Spanish sentence chunk into 16-bit signed mono PCM bytes at [sampleRate].
     * Cooperative cancellation is checked before each denoising step via [isCancelled].
     */
    suspend fun synthesizeChunk(
        text: String,
        profile: VoiceProfile,
        situation: Situation,
        externalRateMultiplier: Float = 1.0f,
        isCancelled: () -> Boolean = { false }
    ): SynthesisOutput? {
        ensureInitialized()
        if (isCancelled()) return null

        val wrapped = SpanishTextNormalizer.wrapForSupertonic(text, "es")
        if (wrapped.isEmpty()) return null

        val textIds = encodeText(wrapped)
        if (textIds.isEmpty()) return null

        return lock.withLock {
            if (isCancelled()) return@withLock null
            val t0 = System.nanoTime()

            val ortEnv = env ?: return@withLock null
            val dpSess = dpSession ?: return@withLock null
            val encSess = textEncSession ?: return@withLock null
            val vecSess = vectorEstSession ?: return@withLock null
            val vocSess = vocoderSession ?: return@withLock null

            val effectiveSpeed = (profile.speedFactor * situation.speedMultiplier * externalRateMultiplier)
                .coerceIn(0.6f, 1.85f)
            val steps = profile.diffusionSteps.coerceIn(5, 10)
            val style = styleEngine.computeStyle(profile, situation.delta)

            val textLen = textIds.size
            val textMask = FloatArray(textLen) { 1.0f }

            var textIdsTensor: OnnxTensor? = null
            var textMaskTensor: OnnxTensor? = null
            var styleDpTensor: OnnxTensor? = null
            var styleTtlTensor: OnnxTensor? = null
            var dpResult: OrtSession.Result? = null
            var encResult: OrtSession.Result? = null
            var latentMaskTensor: OnnxTensor? = null
            var totalStepTensor: OnnxTensor? = null
            var finalLatentTensor: OnnxTensor? = null
            var vocResult: OrtSession.Result? = null

            try {
                textIdsTensor = OnnxTensor.createTensor(
                    ortEnv,
                    LongBuffer.wrap(textIds),
                    longArrayOf(1L, textLen.toLong())
                )
                textMaskTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(textMask),
                    longArrayOf(1L, 1L, textLen.toLong())
                )
                styleDpTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(style.dp),
                    longArrayOf(1L, VoiceStyleEngine.DP_ROWS.toLong(), VoiceStyleEngine.DP_COLS.toLong())
                )
                styleTtlTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(style.ttl),
                    longArrayOf(1L, VoiceStyleEngine.TTL_ROWS.toLong(), VoiceStyleEngine.TTL_COLS.toLong())
                )

                // 1. Duration prediction
                dpResult = dpSess.run(
                    mapOf(
                        "text_ids" to textIdsTensor,
                        "style_dp" to styleDpTensor,
                        "text_mask" to textMaskTensor
                    )
                )
                val rawDuration = extractFirstFloat(dpResult.get(0).value)
                val duration = max(0.35f, rawDuration / effectiveSpeed)
                if (isCancelled()) return@withLock null

                // 2. Text encoding
                encResult = encSess.run(
                    mapOf(
                        "text_ids" to textIdsTensor,
                        "style_ttl" to styleTtlTensor,
                        "text_mask" to textMaskTensor
                    )
                )
                val textEmbTensor = encResult.get(0) as OnnxTensor
                if (isCancelled()) return@withLock null

                // 3. Sample noisy latent [1, 144, latentLen]
                val wavLenTarget = max(1, (duration * sampleRate).toInt())
                val chunkSize = baseChunkSize * chunkCompressFactor
                val latentLen = max(1, (wavLenTarget + chunkSize - 1) / chunkSize)
                val fullLatentDim = latentDim * chunkCompressFactor
                val latentSize = fullLatentDim * latentLen

                val rng = Random()
                var xt = FloatArray(latentSize)
                for (i in 0 until latentSize) {
                    val u1 = max(1e-10, rng.nextDouble())
                    val u2 = rng.nextDouble()
                    xt[i] = (sqrt(-2.0 * ln(u1)) * cos(2.0 * Math.PI * u2)).toFloat()
                }
                val latentMask = FloatArray(latentLen) { 1.0f }

                latentMaskTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(latentMask),
                    longArrayOf(1L, 1L, latentLen.toLong())
                )
                totalStepTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(floatArrayOf(steps.toFloat())),
                    longArrayOf(1L)
                )

                // 4. Flow-matching denoising loop
                for (step in 0 until steps) {
                    if (isCancelled()) return@withLock null
                    val xtTensor = OnnxTensor.createTensor(
                        ortEnv,
                        FloatBuffer.wrap(xt),
                        longArrayOf(1L, fullLatentDim.toLong(), latentLen.toLong())
                    )
                    val curStepTensor = OnnxTensor.createTensor(
                        ortEnv,
                        FloatBuffer.wrap(floatArrayOf(step.toFloat())),
                        longArrayOf(1L)
                    )
                    var vecResult: OrtSession.Result? = null
                    try {
                        vecResult = vecSess.run(
                            mapOf(
                                "noisy_latent" to xtTensor,
                                "text_emb" to textEmbTensor,
                                "style_ttl" to styleTtlTensor,
                                "latent_mask" to latentMaskTensor,
                                "text_mask" to textMaskTensor,
                                "current_step" to curStepTensor,
                                "total_step" to totalStepTensor
                            )
                        )
                        val outTensor = vecResult.get(0) as OnnxTensor
                        val nextXt = FloatArray(latentSize)
                        outTensor.floatBuffer.get(nextXt)
                        xt = nextXt
                    } finally {
                        vecResult?.close()
                        curStepTensor.close()
                        xtTensor.close()
                    }
                }

                if (isCancelled()) return@withLock null

                // 5. Vocoder -> 44.1 kHz mono waveform
                finalLatentTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(xt),
                    longArrayOf(1L, fullLatentDim.toLong(), latentLen.toLong())
                )
                vocResult = vocSess.run(mapOf("latent" to finalLatentTensor))
                val wavTensor = vocResult.get(0) as OnnxTensor
                val wavBuf = wavTensor.floatBuffer
                val totalSamples = min(wavBuf.remaining(), wavLenTarget)
                val wav = FloatArray(totalSamples)
                wavBuf.get(wav, 0, totalSamples)

                val pcm16 = floatToPcm16Le(wav)
                val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
                SynthesisOutput(
                    pcm16 = pcm16,
                    samples = totalSamples,
                    sampleRate = sampleRate,
                    durationSec = totalSamples.toFloat() / sampleRate.toFloat(),
                    elapsedMs = elapsedMs
                )
            } finally {
                vocResult?.close()
                finalLatentTensor?.close()
                totalStepTensor?.close()
                latentMaskTensor?.close()
                encResult?.close()
                dpResult?.close()
                styleTtlTensor?.close()
                styleDpTensor?.close()
                textMaskTensor?.close()
                textIdsTensor?.close()
            }
        }
    }

    private fun encodeText(wrapped: String): LongArray {
        val list = ArrayList<Long>(wrapped.length)
        var i = 0
        while (i < wrapped.length) {
            val cp = wrapped.codePointAt(i)
            i += Character.charCount(cp)
            if (cp in unicodeIndexer.indices) {
                val mapped = unicodeIndexer[cp]
                if (mapped >= 0) {
                    list.add(mapped.toLong())
                }
            }
        }
        return list.toLongArray()
    }

    private fun extractFirstFloat(value: Any?): Float {
        return when (value) {
            is FloatArray -> if (value.isNotEmpty()) value[0] else 1.5f
            is Array<*> -> {
                val first = value.firstOrNull()
                if (first is FloatArray && first.isNotEmpty()) first[0] else 1.5f
            }
            is Float -> value
            else -> 1.5f
        }
    }

    private fun floatToPcm16Le(wav: FloatArray): ByteArray {
        val out = ByteArray(wav.size * 2)
        val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        for (sample in wav) {
            // Gentle soft-clipping to prevent digital harshness on peaks
            val safe = if (sample.isFinite()) sample else 0f
            val clipped = if (safe > 0.98f || safe < -0.98f) tanh(safe.toDouble()).toFloat() else safe
            val s = (clipped * 32767f).toInt().coerceIn(-32768, 32767).toShort()
            bb.putShort(s)
        }
        return out
    }

    companion object {
        private const val TAG = "SupertonicOnnxEngine"

        @Volatile
        private var instance: SupertonicOnnxEngine? = null

        fun getInstance(context: Context): SupertonicOnnxEngine {
            return instance ?: synchronized(this) {
                instance ?: SupertonicOnnxEngine(context.applicationContext).also { instance = it }
            }
        }
    }
}
