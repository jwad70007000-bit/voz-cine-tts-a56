package com.vozcine.tts.tts

import android.content.Context
import com.vozcine.tts.engine.VoiceMode
import com.vozcine.tts.engine.VoiceProfile

/**
 * Persistent preferences for Valeria Cine voice profile.
 */
object VoiceSettingsStore {
    private const val PREFS_NAME = "voz_cine_prefs"
    private const val KEY_MODE = "mode"
    private const val KEY_AGE = "age"
    private const val KEY_DEEP = "authority_deep"
    private const val KEY_SILKY = "silky_cinema"
    private const val KEY_AROUSAL = "expressiveness_arousal"
    private const val KEY_MELODY = "melody_singsong"
    private const val KEY_ANTI_SHRILL = "clarity_anti_shrill"
    private const val KEY_SPEED = "speed_factor"
    private const val KEY_STEPS = "diffusion_steps"

    fun load(context: Context): VoiceProfile {
        val sp = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val modeId = sp.getString(KEY_MODE, VoiceMode.AUTO.id)
        val mode = VoiceMode.entries.firstOrNull { it.id == modeId } ?: VoiceMode.AUTO
        return VoiceProfile(
            mode = mode,
            age = sp.getFloat(KEY_AGE, 0.0f),
            authorityDeep = sp.getFloat(KEY_DEEP, 0.0f),
            silkyCinema = sp.getFloat(KEY_SILKY, 0.0f),
            expressivenessArousal = sp.getFloat(KEY_AROUSAL, 0.0f),
            melodySingsong = sp.getFloat(KEY_MELODY, 0.0f),
            clarityAntiShrill = sp.getFloat(KEY_ANTI_SHRILL, 0.0f),
            speedFactor = sp.getFloat(KEY_SPEED, 1.0f),
            diffusionSteps = sp.getInt(KEY_STEPS, 6).coerceIn(5, 10)
        )
    }

    fun save(context: Context, profile: VoiceProfile) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_MODE, profile.mode.id)
            .putFloat(KEY_AGE, profile.age)
            .putFloat(KEY_DEEP, profile.authorityDeep)
            .putFloat(KEY_SILKY, profile.silkyCinema)
            .putFloat(KEY_AROUSAL, profile.expressivenessArousal)
            .putFloat(KEY_MELODY, profile.melodySingsong)
            .putFloat(KEY_ANTI_SHRILL, profile.clarityAntiShrill)
            .putFloat(KEY_SPEED, profile.speedFactor)
            .putInt(KEY_STEPS, profile.diffusionSteps.coerceIn(5, 10))
            .apply()
    }

    fun reset(context: Context): VoiceProfile {
        val defaults = VoiceProfile()
        save(context, defaults)
        return defaults
    }
}
