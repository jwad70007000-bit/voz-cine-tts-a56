package com.vozcine.tts.engine

import android.content.res.AssetManager
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * Slider configuration for Valeria Cine (bounded to measured Supertonic VoiceLab safe ranges).
 */
data class VoiceProfile(
    val mode: VoiceMode = VoiceMode.AUTO,
    val age: Float = 0.0f,                  // [-1.5, 2.0]  0.0 = ~40 años base (P01)
    val authorityDeep: Float = 0.0f,        // [-2.0, 3.0]  graves y presencia autoritaria
    val silkyCinema: Float = 0.0f,          // [-2.0, 3.0]  suavidad / textura de cine
    val expressivenessArousal: Float = 0.0f,// [-1.5, 1.8]  energía expresiva
    val melodySingsong: Float = 0.0f,       // [-2.0, 2.5]  entonación / musicalidad
    val clarityAntiShrill: Float = 0.0f,    // [-2.0, 4.0]  positivo reduce estridencia (-shrill)
    val speedFactor: Float = 1.0f,          // [0.65, 1.6]  multiplicador de velocidad
    val diffusionSteps: Int = 6             // [5, 10]      calidad / latencia
)

enum class VoiceMode(val id: String, val label: String) {
    AUTO("auto", "Automático"),
    CINE("cine", "Cine / Narración"),
    AUTORIDAD("autoridad", "Autoridad"),
    CERCANA("cercana", "Cercana"),
    ALERTA("alerta", "Alerta"),
    SERENA("serena", "Serena")
}

data class StyleDelta(
    val gender: Float = 0f,
    val age: Float = 0f,
    val arousal: Float = 0f,
    val deep: Float = 0f,
    val silky: Float = 0f,
    val singsong: Float = 0f,
    val shrill: Float = 0f,
    val speedDp: Float = 0f
)

data class ComputedStyle(
    val ttl: FloatArray, // 50 * 256 = 12800
    val dp: FloatArray   // 8 * 16 = 128
)

/**
 * Pure Kotlin math core for combining base Supertonic-3 voice tensors with
 * bounded VoiceLab direction vectors and L2 row re-normalization.
 */
class VoiceStyleEngine(
    private val baseTtl: FloatArray,
    private val baseDp: FloatArray,
    private val vectors: Map<String, Pair<FloatArray, FloatArray>>
) {
    init {
        require(baseTtl.size == TTL_SIZE) { "baseTtl must have $TTL_SIZE floats" }
        require(baseDp.size == DP_SIZE) { "baseDp must have $DP_SIZE floats" }
    }

    fun computeStyle(profile: VoiceProfile, situationalDelta: StyleDelta): ComputedStyle {
        val ttl = baseTtl.copyOf()
        val dp = baseDp.copyOf()

        // Clamp combined offsets to conservative VoiceLab safe ranges so voice stays clear & stable
        val gender = situationalDelta.gender.coerceIn(-1.5f, 1.0f)
        val age = (profile.age + situationalDelta.age).coerceIn(-1.8f, 2.5f)
        val arousal = (profile.expressivenessArousal + situationalDelta.arousal).coerceIn(-2.0f, 2.0f)
        val deep = (profile.authorityDeep + situationalDelta.deep).coerceIn(-3.0f, 4.5f)
        val silky = (profile.silkyCinema + situationalDelta.silky).coerceIn(-3.0f, 3.5f)
        val singsong = (profile.melodySingsong + situationalDelta.melodySingsongOffset()).coerceIn(-3.0f, 2.8f)
        val shrill = (-profile.clarityAntiShrill + situationalDelta.shrill).coerceIn(-6.0f, 1.5f)
        val speedDp = situationalDelta.speedDp.coerceIn(-1.0f, 1.5f)

        applyVector(ttl, dp, "gender", gender)
        applyVector(ttl, dp, "age", age)
        applyVector(ttl, dp, "arousal", arousal)
        applyVector(ttl, dp, "deep", deep)
        applyVector(ttl, dp, "silky", silky)
        applyVector(ttl, dp, "singsong", singsong)
        applyVector(ttl, dp, "shrill", shrill)
        applyVector(ttl, dp, "speed", speedDp)

        // Critical: every row in ttl [50x256] and dp [8x16] must remain unit L2 norm
        renormalizeRows(ttl, TTL_ROWS, TTL_COLS)
        renormalizeRows(dp, DP_ROWS, DP_COLS)

        return ComputedStyle(ttl, dp)
    }

    private fun StyleDelta.melodySingsongOffset(): Float = this.singsong

    private fun applyVector(ttl: FloatArray, dp: FloatArray, key: String, scale: Float) {
        if (scale == 0f) return
        val vec = vectors[key] ?: return
        val vTtl = vec.first
        val vDp = vec.second
        for (i in ttl.indices) {
            ttl[i] += scale * vTtl[i]
        }
        for (i in dp.indices) {
            dp[i] += scale * vDp[i]
        }
    }

    companion object {
        const val TTL_ROWS = 50
        const val TTL_COLS = 256
        const val TTL_SIZE = TTL_ROWS * TTL_COLS // 12800

        const val DP_ROWS = 8
        const val DP_COLS = 16
        const val DP_SIZE = DP_ROWS * DP_COLS // 128

        const val TOTAL_FLOATS = TTL_SIZE + DP_SIZE // 12928
        const val TOTAL_BYTES = TOTAL_FLOATS * 4 // 51712

        private val VECTOR_KEYS = listOf(
            "gender", "age", "arousal", "deep", "silky", "singsong", "shrill", "speed"
        )

        fun renormalizeRows(arr: FloatArray, rows: Int, cols: Int) {
            for (r in 0 until rows) {
                val start = r * cols
                var sumSq = 0.0
                for (c in 0 until cols) {
                    val v = arr[start + c].toDouble()
                    sumSq += v * v
                }
                val norm = sqrt(sumSq).toFloat()
                if (norm > 1e-8f) {
                    val inv = 1.0f / norm
                    for (c in 0 until cols) {
                        arr[start + c] *= inv
                    }
                }
            }
        }

        fun fromAssets(assets: AssetManager): VoiceStyleEngine {
            val (baseTtl, baseDp) = readStyleBin(assets.open("voices/base_valeria.bin"))
            val map = HashMap<String, Pair<FloatArray, FloatArray>>(VECTOR_KEYS.size)
            for (key in VECTOR_KEYS) {
                map[key] = readStyleBin(assets.open("voices/vec_$key.bin"))
            }
            return VoiceStyleEngine(baseTtl, baseDp, map)
        }

        fun readStyleBin(input: InputStream): Pair<FloatArray, FloatArray> {
            val bytes = input.use { it.readBytes() }
            require(bytes.size == TOTAL_BYTES) {
                "Expected $TOTAL_BYTES bytes in voice style bin, got ${bytes.size}"
            }
            val fb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val ttl = FloatArray(TTL_SIZE)
            val dp = FloatArray(DP_SIZE)
            fb.get(ttl)
            fb.get(dp)
            return ttl to dp
        }
    }
}
