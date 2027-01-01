package com.vozcine.tts.tts

import android.content.Context
import com.vozcine.tts.engine.VoiceMode
import com.vozcine.tts.engine.VoiceProfile

/**
 * Persistent preferences for Valeria Cine (castellano de España) voice profile.
 */
object VoiceSettingsStore {
    private const val PREFS_NAME = "voz_cine_v31b_prefs"
    private const val KEY_MODE = "mode"
    private const val KEY_MATURITY = "maturity"
    private const val KEY_AUTHORITY = "authority"
    private const val KEY_SMOOTH = "cinema_smooth"
    private const val KEY_EXPR = "expressiveness"
    private const val KEY_SPEED = "speed_factor"

    fun load(context: Context): VoiceProfile {
        val defaults = VoiceProfile()
        val sp = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val modeId = sp.getString(KEY_MODE, defaults.mode.id)
        val mode = VoiceMode.entries.firstOrNull { it.id == modeId } ?: defaults.mode
        return VoiceProfile(
            mode = mode,
            maturity = sp.getFloat(KEY_MATURITY, defaults.maturity).coerceIn(0f, 1f),
            authority = sp.getFloat(KEY_AUTHORITY, defaults.authority).coerceIn(0f, 1f),
            cinemaSmooth = sp.getFloat(KEY_SMOOTH, defaults.cinemaSmooth).coerceIn(0f, 1f),
            expressiveness = sp.getFloat(KEY_EXPR, defaults.expressiveness).coerceIn(0f, 1.5f),
            speedFactor = sp.getFloat(KEY_SPEED, defaults.speedFactor).coerceIn(0.70f, 1.40f)
        )
    }

    fun save(context: Context, profile: VoiceProfile) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_MODE, profile.mode.id)
            .putFloat(KEY_MATURITY, profile.maturity.coerceIn(0f, 1f))
            .putFloat(KEY_AUTHORITY, profile.authority.coerceIn(0f, 1f))
            .putFloat(KEY_SMOOTH, profile.cinemaSmooth.coerceIn(0f, 1f))
            .putFloat(KEY_EXPR, profile.expressiveness.coerceIn(0f, 1.5f))
            .putFloat(KEY_SPEED, profile.speedFactor.coerceIn(0.70f, 1.40f))
            .apply()
    }

    fun reset(context: Context): VoiceProfile {
        val defaults = VoiceProfile()
        save(context, defaults)
        return defaults
    }
}
