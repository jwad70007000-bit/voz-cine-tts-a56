package com.vozcine.tts.engine

import android.content.res.AssetManager
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Slider configuration for Valeria Cine (Kokoro-82M Castilian Spanish blending).
 * All blends stay anchored on native Castilian Spanish `ef_dora` (>= 55% weight)
 * so Peninsular `c/z` (/θ/) pronunciation remains crisp and authentic.
 */
data class VoiceProfile(
    val mode: VoiceMode = VoiceMode.AUTO,
    val maturity: Float = 0.50f,        // [0.0, 1.0]  madurez vocal (~40 años)
    val authority: Float = 0.55f,       // [0.0, 1.0]  firmeza / presencia autoritaria
    val cinemaSmooth: Float = 0.55f,    // [0.0, 1.0]  calidez / suavidad de cine
    val expressiveness: Float = 0.85f,  // [0.0, 1.5]  intensidad del cambio situacional
    val speedFactor: Float = 0.98f      // [0.70, 1.40] multiplicador de velocidad
)

enum class VoiceMode(val id: String, val label: String) {
    AUTO("auto", "Automático"),
    CINE("cine", "Cine / Narración"),
    AUTORIDAD("autoridad", "Autoridad"),
    CERCANA("cercana", "Cercana"),
    ALERTA("alerta", "Alerta"),
    SERENA("serena", "Serena")
}

/**
 * Normalized blend weights across the 6 Kokoro-82M voice embeddings.
 */
data class VoiceBlendDelta(
    val isabella: Float = 0f,
    val emma: Float = 0f,
    val kore: Float = 0f,
    val nicole: Float = 0f,
    val alex: Float = 0f
)

/**
 * Blends Kokoro-82M `[510, 256]` float32 voice style tables in real time.
 */
class VoiceStyleEngine(
    private val tables: Map<String, FloatArray>
) {
    init {
        require(tables.containsKey(ANCHOR_VOICE)) { "Missing anchor voice $ANCHOR_VOICE" }
        tables.forEach { (k, arr) ->
            require(arr.size == TABLE_FLOATS) {
                "Voice table $k must have $TABLE_FLOATS floats, got ${arr.size}"
            }
        }
    }

    /**
     * Computes normalized weights summing to 1.0 with `ef_dora` anchored >= [MIN_ANCHOR_WEIGHT].
     */
    fun computeWeights(profile: VoiceProfile, situation: Situation): Map<String, Float> {
        val expr = profile.expressiveness.coerceIn(0f, 1.5f)
        val mat = profile.maturity.coerceIn(0f, 1f)
        val auth = profile.authority.coerceIn(0f, 1f)
        val smooth = profile.cinemaSmooth.coerceIn(0f, 1f)
        val d = situation.delta

        // Companion weights shaped by user sliders + situational delta
        var wIsabella = (0.06f + 0.08f * smooth + 0.04f * mat + d.isabella * expr).coerceAtLeast(0f)
        var wEmma = (0.03f + 0.06f * auth + d.emma * expr).coerceAtLeast(0f)
        var wKore = (0.02f + 0.06f * auth + d.kore * expr).coerceAtLeast(0f)
        var wNicole = (0.01f + 0.06f * smooth + d.nicole * expr).coerceAtLeast(0f)
        // Very subtle Castilian mid-baritone resonance for mature 40yo chest warmth (capped at 0.08)
        var wAlex = (0.01f + 0.04f * mat + d.alex * expr).coerceIn(0f, 0.08f)

        val maxCompanionSum = 1.0f - MIN_ANCHOR_WEIGHT
        val companionSum = wIsabella + wEmma + wKore + wNicole + wAlex
        if (companionSum > maxCompanionSum) {
            val scale = maxCompanionSum / companionSum
            wIsabella *= scale
            wEmma *= scale
            wKore *= scale
            wNicole *= scale
            wAlex *= scale
        }

        val wDora = (1.0f - (wIsabella + wEmma + wKore + wNicole + wAlex)).coerceIn(MIN_ANCHOR_WEIGHT, 1.0f)

        return linkedMapOf(
            ANCHOR_VOICE to wDora,
            VOICE_ISABELLA to wIsabella,
            VOICE_EMMA to wEmma,
            VOICE_KORE to wKore,
            VOICE_NICOLE to wNicole,
            VOICE_ALEX to wAlex
        )
    }

    /**
     * Computes the `[256]` float32 style vector for the given phoneme sequence length.
     */
    fun computeStyleVector(
        profile: VoiceProfile,
        situation: Situation,
        phonemeTokenCount: Int
    ): FloatArray {
        val rowIdx = phonemeTokenCount.coerceIn(0, MAX_TOKENS - 1)
        val rowOffset = rowIdx * STYLE_DIM
        val weights = computeWeights(profile, situation)
        val out = FloatArray(STYLE_DIM)

        for ((voiceKey, weight) in weights) {
            if (weight <= 0f) continue
            val table = tables[voiceKey] ?: continue
            for (c in 0 until STYLE_DIM) {
                out[c] += weight * table[rowOffset + c]
            }
        }
        return out
    }

    companion object {
        const val MAX_TOKENS = 510
        const val STYLE_DIM = 256
        const val TABLE_FLOATS = MAX_TOKENS * STYLE_DIM // 130,560
        const val TABLE_BYTES = TABLE_FLOATS * 4        // 522,240
        const val MIN_ANCHOR_WEIGHT = 0.62f

        const val ANCHOR_VOICE = "ef_dora"
        const val VOICE_ISABELLA = "bf_isabella"
        const val VOICE_EMMA = "bf_emma"
        const val VOICE_KORE = "af_kore"
        const val VOICE_NICOLE = "af_nicole"
        const val VOICE_ALEX = "em_alex"

        val ALL_VOICES = listOf(
            ANCHOR_VOICE,
            VOICE_ISABELLA,
            VOICE_EMMA,
            VOICE_KORE,
            VOICE_NICOLE,
            VOICE_ALEX
        )

        fun fromAssets(assets: AssetManager): VoiceStyleEngine {
            val map = HashMap<String, FloatArray>(ALL_VOICES.size)
            for (name in ALL_VOICES) {
                map[name] = readVoiceBin(assets.open("kokoro/voices/$name.bin"))
            }
            return VoiceStyleEngine(map)
        }

        fun readVoiceBin(input: InputStream): FloatArray {
            val bytes = input.use { it.readBytes() }
            require(bytes.size == TABLE_BYTES) {
                "Expected $TABLE_BYTES bytes in Kokoro voice bin, got ${bytes.size}"
            }
            val arr = FloatArray(TABLE_FLOATS)
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(arr)
            return arr
        }
    }
}
