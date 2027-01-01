package com.vozcine.tts.tts

import android.content.Context
import com.vozcine.tts.engine.VoiceMode
import com.vozcine.tts.engine.VoiceProfile

/**
 * Persistent preferences for Valeria Cine (Kokoro-82M Castilian es-ES) voice profile.
 */
object VoiceSettingsStore {
    private const val PREFS_NAME = "voz_cine_v2_prefs"
    private const val KEY_MODE = "mode"
    private const val KEY_MATURITY = "maturity"
    private const val KEY_AUTHORITY = "authority"
    private const val KEY_SMOOTH = "cinema_smooth"
    private const val KEY_EXPR = "expressiveness"
    private const val KEY_SPEED = "speed_factor"

    fun load(context: Context): VoiceProfile {
        val sp = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val modeId = sp.getString(KEY_MODE, VoiceMode.AUTO.id)
        val mode = VoiceMode.entries.firstOrNull { it.id == modeId } ?: VoiceMode.AUTO
        return VoiceProfile(
            mode = mode,
            maturity = sp.getFloat(KEY_MATURITY, 0.50f).coerceIn(0f, 1f),
            authority = sp.getFloat(KEY_AUTHORITY, 0.55f).coerceIn(0f, 1f),
            cinemaSmooth = sp.getFloat(KEY_SMOOTH, 0.55f).coerceIn(0f, 1f),
            expressiveness = sp.getFloat(KEY_EXPR, 0.85f).coerceIn(0f, 1.5f),
            speedFactor = sp.getFloat(KEY_SPEED, 0.98f).coerceIn(0.70f, 1.40f)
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
