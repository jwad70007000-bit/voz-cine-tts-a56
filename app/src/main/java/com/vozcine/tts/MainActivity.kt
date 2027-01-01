package com.vozcine.tts

import android.content.ContentValues
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.provider.Settings
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.button.MaterialButton
import com.google.android.material.chip.ChipGroup
import com.google.android.material.slider.Slider
import com.google.android.material.textfield.TextInputEditText
import com.vozcine.tts.engine.SituationalProsodyAnalyzer
import com.vozcine.tts.engine.SpanishTextNormalizer
import com.vozcine.tts.engine.SupertonicOnnxEngine
import com.vozcine.tts.engine.VoiceMode
import com.vozcine.tts.engine.VoiceProfile
import com.vozcine.tts.tts.VoiceSettingsStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {

    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var engine: SupertonicOnnxEngine
    private lateinit var profile: VoiceProfile

    private var activeJob: Job? = null
    private var audioTrack: AudioTrack? = null
    private val cancelPlayback = AtomicBoolean(false)

    private lateinit var tvStatus: TextView
    private lateinit var tvPlaybackInfo: TextView
    private lateinit var etSample: TextInputEditText
    private lateinit var chipGroupMode: ChipGroup
    private lateinit var btnSpeak: MaterialButton
    private lateinit var btnExport: MaterialButton

    private lateinit var sliderAge: Slider
    private lateinit var sliderDeep: Slider
    private lateinit var sliderSilky: Slider
    private lateinit var sliderArousal: Slider
    private lateinit var sliderMelody: Slider
    private lateinit var sliderSpeed: Slider
    private lateinit var sliderSteps: Slider

    private lateinit var lblAge: TextView
    private lateinit var lblDeep: TextView
    private lateinit var lblSilky: TextView
    private lateinit var lblArousal: TextView
    private lateinit var lblMelody: TextView
    private lateinit var lblSpeed: TextView
    private lateinit var lblSteps: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        engine = SupertonicOnnxEngine.getInstance(applicationContext)
        profile = VoiceSettingsStore.load(applicationContext)

        bindViews()
        applyProfileToUi(profile)
        wireListeners()
        warmUpEngine()
    }

    private fun bindViews() {
        tvStatus = findViewById(R.id.tvEngineStatus)
        tvPlaybackInfo = findViewById(R.id.tvPlaybackInfo)
        etSample = findViewById(R.id.etSampleText)
        chipGroupMode = findViewById(R.id.chipGroupMode)
        btnSpeak = findViewById(R.id.btnSpeakTest)
        btnExport = findViewById(R.id.btnExportWav)

        sliderAge = findViewById(R.id.sliderAge)
        sliderDeep = findViewById(R.id.sliderDeep)
        sliderSilky = findViewById(R.id.sliderSilky)
        sliderArousal = findViewById(R.id.sliderArousal)
        sliderMelody = findViewById(R.id.sliderMelody)
        sliderSpeed = findViewById(R.id.sliderSpeed)
        sliderSteps = findViewById(R.id.sliderSteps)

        lblAge = findViewById(R.id.lblAge)
        lblDeep = findViewById(R.id.lblDeep)
        lblSilky = findViewById(R.id.lblSilky)
        lblArousal = findViewById(R.id.lblArousal)
        lblMelody = findViewById(R.id.lblMelody)
        lblSpeed = findViewById(R.id.lblSpeed)
        lblSteps = findViewById(R.id.lblSteps)
    }

    private fun applyProfileToUi(p: VoiceProfile) {
        val chipId = when (p.mode) {
            VoiceMode.AUTO -> R.id.chipAuto
            VoiceMode.CINE -> R.id.chipCine
            VoiceMode.AUTORIDAD -> R.id.chipAutoridad
            VoiceMode.CERCANA -> R.id.chipCercana
            VoiceMode.ALERTA -> R.id.chipAlerta
            VoiceMode.SERENA -> R.id.chipSerena
        }
        chipGroupMode.check(chipId)

        sliderAge.value = p.age.coerceIn(-1.5f, 2.0f)
        sliderDeep.value = p.authorityDeep.coerceIn(-2.0f, 3.0f)
        sliderSilky.value = p.silkyCinema.coerceIn(-2.0f, 3.0f)
        sliderArousal.value = p.expressivenessArousal.coerceIn(-1.5f, 1.8f)
        sliderMelody.value = p.melodySingsong.coerceIn(-2.0f, 2.5f)
        sliderSpeed.value = p.speedFactor.coerceIn(0.7f, 1.5f)
        sliderSteps.value = p.diffusionSteps.coerceIn(5, 10).toFloat()
        updateSliderLabels()
    }

    private fun updateSliderLabels() {
        lblAge.text = String.format(Locale("es", "ES"), "Edad / Madurez: %.2f", sliderAge.value)
        lblDeep.text = String.format(Locale("es", "ES"), "Autoridad / Graves: %.2f", sliderDeep.value)
        lblSilky.text = String.format(Locale("es", "ES"), "Suavidad / Cine: %.2f", sliderSilky.value)
        lblArousal.text = String.format(Locale("es", "ES"), "Expresividad: %.2f", sliderArousal.value)
        lblMelody.text = String.format(Locale("es", "ES"), "Melodía / Entonación: %.2f", sliderMelody.value)
        lblSpeed.text = String.format(Locale("es", "ES"), "Velocidad: %.2f×", sliderSpeed.value)
        lblSteps.text = "Calidad (pasos difusión): ${sliderSteps.value.toInt()}"
    }

    private fun saveCurrentProfile() {
        val mode = when (chipGroupMode.checkedChipId) {
            R.id.chipCine -> VoiceMode.CINE
            R.id.chipAutoridad -> VoiceMode.AUTORIDAD
            R.id.chipCercana -> VoiceMode.CERCANA
            R.id.chipAlerta -> VoiceMode.ALERTA
            R.id.chipSerena -> VoiceMode.SERENA
            else -> VoiceMode.AUTO
        }
        profile = VoiceProfile(
            mode = mode,
            age = sliderAge.value,
            authorityDeep = sliderDeep.value,
            silkyCinema = sliderSilky.value,
            expressivenessArousal = sliderArousal.value,
            melodySingsong = sliderMelody.value,
            clarityAntiShrill = 0.0f,
            speedFactor = sliderSpeed.value,
            diffusionSteps = sliderSteps.value.toInt()
        )
        VoiceSettingsStore.save(applicationContext, profile)
        updateSliderLabels()
    }

    private fun wireListeners() {
        findViewById<MaterialButton>(R.id.btnOpenTtsSettings).setOnClickListener {
            openTtsSettings()
        }

        findViewById<MaterialButton>(R.id.btnPresetCine).setOnClickListener {
            etSample.setText("En la quietud de la madrugada, una sola decisión puede cambiar el destino de toda una ciudad.")
        }
        findViewById<MaterialButton>(R.id.btnPresetAutoridad).setOnClickListener {
            etSample.setText("¡Atención! Aviso importante: se requiere tu confirmación inmediata antes de continuar.")
        }
        findViewById<MaterialButton>(R.id.btnPresetPregunta).setOnClickListener {
            etSample.setText("¿Qué película, artículo o audiolibro te gustaría escuchar ahora mismo en tu teléfono?")
        }
        findViewById<MaterialButton>(R.id.btnPresetCalma).setOnClickListener {
            etSample.setText("Respira despacio, baja la mirada y descansa. Todo está tranquilo esta noche.")
        }

        chipGroupMode.setOnCheckedStateChangeListener { _, _ -> saveCurrentProfile() }

        val sliderChangeListener = Slider.OnChangeListener { _, _, _ -> saveCurrentProfile() }
        listOf(sliderAge, sliderDeep, sliderSilky, sliderArousal, sliderMelody, sliderSpeed, sliderSteps)
            .forEach { it.addOnChangeListener(sliderChangeListener) }

        findViewById<MaterialButton>(R.id.btnResetVoice).setOnClickListener {
            profile = VoiceSettingsStore.reset(applicationContext)
            applyProfileToUi(profile)
            Toast.makeText(this, "Ajustes de Valeria Cine restaurados", Toast.LENGTH_SHORT).show()
        }

        btnSpeak.setOnClickListener {
            if (activeJob?.isActive == true) {
                stopPlayback()
            } else {
                synthesizeAndPlay()
            }
        }

        btnExport.setOnClickListener {
            synthesizeAndExportWav()
        }
    }

    private fun warmUpEngine() {
        uiScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    engine.ensureInitialized { status ->
                        runOnUiThread {
                            tvStatus.text = "● $status"
                        }
                    }
                }
                tvStatus.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.cinema_green))
                tvStatus.text = "● Lista (100% offline · 44,1 kHz)"
            } catch (e: Exception) {
                tvStatus.text = "● Error cargando modelo: ${e.localizedMessage}"
            }
        }
    }

    private fun openTtsSettings() {
        val intent = Intent("com.android.settings.TTS_SETTINGS")
        try {
            startActivity(intent)
        } catch (_: Exception) {
            try {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            } catch (_: Exception) {
                Toast.makeText(
                    this,
                    "Abre Ajustes → Administración general → Texto a voz",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    private fun stopPlayback() {
        cancelPlayback.set(true)
        activeJob?.cancel()
        audioTrack?.let {
            try {
                it.pause()
                it.flush()
                it.release()
            } catch (_: Exception) {
            }
        }
        audioTrack = null
        btnSpeak.text = "Escuchar prueba"
        tvPlaybackInfo.text = "Reproducción detenida."
    }

    private fun synthesizeAndPlay() {
        val text = etSample.text?.toString().orEmpty().trim()
        if (text.isEmpty()) {
            Toast.makeText(this, "Escribe una frase para probar la voz", Toast.LENGTH_SHORT).show()
            return
        }
        saveCurrentProfile()
        cancelPlayback.set(false)
        btnSpeak.text = "Detener"
        tvPlaybackInfo.text = "Sintetizando offline…"

        activeJob = uiScope.launch {
            try {
                val (pcm, sr, situations, totalMs, totalDur) = withContext(Dispatchers.IO) {
                    engine.ensureInitialized()
                    val chunks = SpanishTextNormalizer.splitIntoChunks(text, maxLen = 240)
                    val pcmOut = ByteArrayOutputStream()
                    val silenceGap = ByteArray((engine.sampleRate * 0.22f).toInt() * 2)
                    val labels = LinkedHashSet<String>()
                    var elapsed = 0L
                    var duration = 0f

                    for ((idx, chunk) in chunks.withIndex()) {
                        if (cancelPlayback.get()) break
                        val sit = SituationalProsodyAnalyzer.analyze(chunk, profile.mode)
                        labels.add(sit.displayName)
                        val res = engine.synthesizeChunk(
                            text = chunk,
                            profile = profile,
                            situation = sit,
                            isCancelled = { cancelPlayback.get() }
                        ) ?: break
                        pcmOut.write(res.pcm16)
                        elapsed += res.elapsedMs
                        duration += res.durationSec
                        if (idx < chunks.lastIndex) {
                            pcmOut.write(silenceGap)
                            duration += 0.22f
                        }
                    }
                    SynthBundle(pcmOut.toByteArray(), engine.sampleRate, labels.joinToString(" + "), elapsed, duration)
                }

                if (cancelPlayback.get() || pcm.isEmpty()) {
                    btnSpeak.text = "Escuchar prueba"
                    return@launch
                }

                val rtf = if (totalDur > 0.01f) (totalMs / 1000f) / totalDur else 0f
                tvPlaybackInfo.text = String.format(
                    Locale("es", "ES"),
                    "Tono: %s · %.1fs de audio · generado en %.1fs (RTF %.2f×)",
                    situations, totalDur, totalMs / 1000f, rtf
                )

                withContext(Dispatchers.IO) {
                    playPcm16(pcm, sr)
                }
            } catch (e: Exception) {
                tvPlaybackInfo.text = "Error: ${e.localizedMessage}"
            } finally {
                btnSpeak.text = "Escuchar prueba"
            }
        }
    }

    private fun playPcm16(pcm: ByteArray, sampleRate: Int) {
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(maxOf(minBuf, 8192))
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()

        audioTrack = track
        track.play()
        var offset = 0
        val chunkSize = 8192
        while (offset < pcm.size && !cancelPlayback.get()) {
            val len = minOf(chunkSize, pcm.size - offset)
            track.write(pcm, offset, len)
            offset += len
        }
        try {
            track.stop()
            track.release()
        } catch (_: Exception) {
        }
        if (audioTrack === track) audioTrack = null
    }

    private fun synthesizeAndExportWav() {
        val text = etSample.text?.toString().orEmpty().trim()
        if (text.isEmpty()) return
        saveCurrentProfile()
        btnExport.isEnabled = false
        tvPlaybackInfo.text = "Exportando WAV…"

        uiScope.launch {
            try {
                val fileName = "ValeriaCine_${System.currentTimeMillis()}.wav"
                val savedLocation = withContext(Dispatchers.IO) {
                    engine.ensureInitialized()
                    val chunks = SpanishTextNormalizer.splitIntoChunks(text, maxLen = 240)
                    val pcmOut = ByteArrayOutputStream()
                    val silenceGap = ByteArray((engine.sampleRate * 0.22f).toInt() * 2)
                    for ((idx, chunk) in chunks.withIndex()) {
                        val sit = SituationalProsodyAnalyzer.analyze(chunk, profile.mode)
                        val res = engine.synthesizeChunk(chunk, profile, sit) ?: continue
                        pcmOut.write(res.pcm16)
                        if (idx < chunks.lastIndex) pcmOut.write(silenceGap)
                    }
                    val wavBytes = buildWavFile(pcmOut.toByteArray(), engine.sampleRate)
                    writeWavToDownloads(fileName, wavBytes)
                }
                tvPlaybackInfo.text = "WAV guardado en: $savedLocation"
                Toast.makeText(this@MainActivity, "Guardado en Descargas/VozCineTTS", Toast.LENGTH_LONG).show()
            } catch (e: Exception) {
                tvPlaybackInfo.text = "Error exportando WAV: ${e.localizedMessage}"
            } finally {
                btnExport.isEnabled = true
            }
        }
    }

    private fun buildWavFile(pcm: ByteArray, sampleRate: Int): ByteArray {
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        val byteRate = sampleRate * 2
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(36 + pcm.size)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1) // PCM
        header.putShort(1) // Mono
        header.putInt(sampleRate)
        header.putInt(byteRate)
        header.putShort(2) // Block align
        header.putShort(16) // Bits per sample
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(pcm.size)
        return header.array() + pcm
    }

    private fun writeWavToDownloads(fileName: String, wavBytes: ByteArray): String {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                put(MediaStore.Downloads.MIME_TYPE, "audio/wav")
                put(MediaStore.Downloads.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/VozCineTTS")
            }
            val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("No se pudo crear archivo en Descargas")
            contentResolver.openOutputStream(uri)?.use { it.write(wavBytes) }
            "Descargas/VozCineTTS/$fileName"
        } else {
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
                "VozCineTTS"
            ).apply { mkdirs() }
            val file = File(dir, fileName)
            file.writeBytes(wavBytes)
            file.absolutePath
        }
    }

    override fun onDestroy() {
        stopPlayback()
        uiScope.cancel()
        super.onDestroy()
    }

    private data class SynthBundle(
        val pcm: ByteArray,
        val sampleRate: Int,
        val situations: String,
        val elapsedMs: Long,
        val durationSec: Float
    )
}
