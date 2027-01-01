package com.vozcine.tts.tts

import android.app.Activity
import android.os.Bundle

/**
 * Reports voice data as already installed (all Kokoro-82M Castilian assets are bundled offline).
 */
class InstallVoiceDataActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setResult(Activity.RESULT_OK)
        finish()
    }
}
