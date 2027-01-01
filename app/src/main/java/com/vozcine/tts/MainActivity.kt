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
import com.vozcine.tts.engine.CastellanoEngine
import com.vozcine.tts.engine.PausePlanner
import com.vozcine.tts.engine.SituationalProsodyAnalyzer
import com.vozcine.tts.engine.SpanishTextNormalizer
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
    private lateinit var engine: CastellanoEngine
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

    private lateinit var sliderMaturity: Slider
    private lateinit var sliderAuthority: Slider
    private lateinit var sliderSmooth: Slider
    private lateinit var sliderExpr: Slider
    private lateinit var sliderSpeed: Slider

    private lateinit var lblMaturity: TextView
    private lateinit var lblAuthority: TextView
    private lateinit var lblSmooth: TextView
    private lateinit var lblExpr: TextView
    private lateinit var lblSpeed: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        engine = CastellanoEngine.getInstance(applicationContext)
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

        sliderMaturity = findViewById(R.id.sliderMaturity)
        sliderAuthority = findViewById(R.id.sliderAuthority)
        sliderSmooth = findViewById(R.id.sliderSmooth)
        sliderExpr = findViewById(R.id.sliderExpr)
        sliderSpeed = findViewById(R.id.sliderSpeed)

        lblMaturity = findViewById(R.id.lblMaturity)
        lblAuthority = findViewById(R.id.lblAuthority)
        lblSmooth = findViewById(R.id.lblSmooth)
        lblExpr = findViewById(R.id.lblExpr)
        lblSpeed = findViewById(R.id.lblSpeed)
    }

    private fun applyProfileToUi(p: VoiceProfile) {
        val chipId = when (p.mode) {
            VoiceMode.DELEITE -> R.id.chipDeleite
            VoiceMode.AUTO -> R.id.chipAuto
            VoiceMode.CINE -> R.id.chipCine
            VoiceMode.AUTORIDAD -> R.id.chipAutoridad
            VoiceMode.CERCANA -> R.id.chipCercana
            VoiceMode.ALERTA -> R.id.chipAlerta
            VoiceMode.SERENA -> R.id.chipSerena
        }
        chipGroupMode.check(chipId)

        sliderMaturity.value = p.maturity.coerceIn(0f, 1f)
        sliderAuthority.value = p.authority.coerceIn(0f, 1f)
        sliderSmooth.value = p.cinemaSmooth.coerceIn(0f, 1f)
        sliderExpr.value = p.expressiveness.coerceIn(0f, 1.5f)
        sliderSpeed.value = p.speedFactor.coerceIn(0.70f, 1.40f)
        updateSliderLabels()
    }

    private fun updateSliderLabels() {
        lblMaturity.text = "Madurez (voz más grave): ${(sliderMaturity.value * 100).toInt()}%"
        lblAuthority.text = "Autoridad / Firmeza: ${(sliderAuthority.value * 100).toInt()}%"
        lblSmooth.text = "Suavidad / Cine: ${(sliderSmooth.value * 100).toInt()}%"
        lblExpr.text = "Expresividad situacional: ${(sliderExpr.value * 100).toInt()}%"
        lblSpeed.text = String.format(Locale("es", "ES"), "Velocidad: %.2f×", sliderSpeed.value)
    }

    private fun saveCurrentProfile() {
        val mode = when (chipGroupMode.checkedChipId) {
            R.id.chipAuto -> VoiceMode.AUTO
            R.id.chipCine -> VoiceMode.CINE
            R.id.chipAutoridad -> VoiceMode.AUTORIDAD
            R.id.chipCercana -> VoiceMode.CERCANA
            R.id.chipAlerta -> VoiceMode.ALERTA
            R.id.chipSerena -> VoiceMode.SERENA
            else -> VoiceMode.DELEITE
        }
        profile = VoiceProfile(
            mode = mode,
            maturity = sliderMaturity.value,
            authority = sliderAuthority.value,
            cinemaSmooth = sliderSmooth.value,
            expressiveness = sliderExpr.value,
            speedFactor = sliderSpeed.value
        )
        VoiceSettingsStore.save(applicationContext, profile)
        updateSliderLabels()
    }

    private fun wireListeners() {
        findViewById<MaterialButton>(R.id.btnOpenTtsSettings).setOnClickListener {
            openTtsSettings()
        }

        findViewById<MaterialButton>(R.id.btnPresetLibro).setOnClickListener {
            etSample.setText(
                "La tarde caía despacio sobre la plaza mayor, mientras el viento arrastraba el olor a pan reciente y lluvia temprana. Clara cerró la ventana y escuchó el silencio de su casa.\n\n" +
                    "Sobre la mesa descansaba un cuaderno azul; dentro guardaba notas escritas durante diez años de viajes. ¿Cuántas veces pasamos de largo frente a lo esencial?"
            )
        }
        findViewById<MaterialButton>(R.id.btnPresetCine).setOnClickListener {
            etSample.setText("En la quietud de la madrugada, una sola decisión puede cambiar el corazón de la ciudad.")
        }
        findViewById<MaterialButton>(R.id.btnPresetAutoridad).setOnClickListener {
            etSample.setText("¡Atención! Aviso importante: se requiere tu confirmación inmediata a las 14:30.")
        }
        findViewById<MaterialButton>(R.id.btnPresetPregunta).setOnClickListener {
            etSample.setText("¿Qué noticia, canción o audiolibro te apetece escuchar hoy en tu teléfono?")
        }
        findViewById<MaterialButton>(R.id.btnPresetCalma).setOnClickListener {
            etSample.setText("Respira despacio, baja la luz y descansa. Todo está tranquilo esta noche.")
        }

        chipGroupMode.setOnCheckedStateChangeListener { _, _ -> saveCurrentProfile() }

        val sliderChangeListener = Slider.OnChangeListener { _, _, _ -> saveCurrentProfile() }
        listOf(sliderMaturity, sliderAuthority, sliderSmooth, sliderExpr, sliderSpeed)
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
                tvStatus.text = "● Lista · Castellano de España · sin conexión"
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
        tvPlaybackInfo.text = "Sintetizando offline en castellano…"

        activeJob = uiScope.launch {
            try {
                val bundle = withContext(Dispatchers.IO) {
                    engine.ensureInitialized()
                    val chunks = SpanishTextNormalizer.splitIntoReadingChunks(
                        rawText = text,
                        deleiteClauseSplit = profile.mode == VoiceMode.DELEITE
                    )
                    val pcmOut = ByteArrayOutputStream()
                    val labels = LinkedHashSet<String>()
                    var elapsed = 0L
                    var duration = 0f

                    for ((idx, chunk) in chunks.withIndex()) {
                        if (cancelPlayback.get()) break
                        val sit = SituationalProsodyAnalyzer.analyze(chunk.text, profile.mode)
                        labels.add(sit.displayName)
                        val res = engine.synthesizeChunk(
                            text = chunk.text,
                            profile = profile,
                            situation = sit,
                            sentenceIndexInParagraph = chunk.sentenceIndexInParagraph,
                            sentencesInParagraph = chunk.sentencesInParagraph,
                            isCancelled = { cancelPlayback.get() }
                        ) ?: break
                        pcmOut.write(res.pcm16)
                        elapsed += res.elapsedMs
                        duration += res.durationSec
                        val pauseMs = PausePlanner.pauseMs(chunk, idx, sit, profile.mode)
                        if (pauseMs > 0) {
                            pcmOut.write(silence(pauseMs))
                            duration += pauseMs / 1000f
                        }
                    }
                    SynthBundle(pcmOut.toByteArray(), engine.sampleRate, labels.joinToString(" + "), elapsed, duration)
                }

                if (cancelPlayback.get() || bundle.pcm.isEmpty()) {
                    btnSpeak.text = "Escuchar prueba"
                    return@launch
                }

                val rtf = if (bundle.durationSec > 0.01f) (bundle.elapsedMs / 1000f) / bundle.durationSec else 0f
                tvPlaybackInfo.text = String.format(
                    Locale("es", "ES"),
                    "Tono: %s · %.1fs de audio · generado en %.1fs (RTF %.2f×)",
                    bundle.situations, bundle.durationSec, bundle.elapsedMs / 1000f, rtf
                )

                withContext(Dispatchers.IO) {
                    playPcm16(bundle.pcm, bundle.sampleRate)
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
                val fileName = "ValeriaCine_Deleite_${System.currentTimeMillis()}.wav"
                val savedLocation = withContext(Dispatchers.IO) {
                    engine.ensureInitialized()
                    val chunks = SpanishTextNormalizer.splitIntoReadingChunks(
                        rawText = text,
                        deleiteClauseSplit = profile.mode == VoiceMode.DELEITE
                    )
                    val pcmOut = ByteArrayOutputStream()
                    for ((idx, chunk) in chunks.withIndex()) {
                        val sit = SituationalProsodyAnalyzer.analyze(chunk.text, profile.mode)
                        val res = engine.synthesizeChunk(
                            text = chunk.text,
                            profile = profile,
                            situation = sit,
                            sentenceIndexInParagraph = chunk.sentenceIndexInParagraph,
                            sentencesInParagraph = chunk.sentencesInParagraph
                        ) ?: continue
                        pcmOut.write(res.pcm16)
                        val pauseMs = PausePlanner.pauseMs(chunk, idx, sit, profile.mode)
                        if (pauseMs > 0) pcmOut.write(silence(pauseMs))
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

    private fun silence(ms: Int): ByteArray = ByteArray(engine.sampleRate * ms / 1000 * 2)

    private fun buildWavFile(pcm: ByteArray, sampleRate: Int): ByteArray {
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        val byteRate = sampleRate * 2
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(36 + pcm.size)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1)
        header.putShort(1)
        header.putInt(sampleRate)
        header.putInt(byteRate)
        header.putShort(2)
        header.putShort(16)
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
