package com.vozcine.tts.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Acabado de estudio de cine: tono coherente + contorno final de frase (pregunta/cadencia),
 * calidez de pecho (205 Hz), presencia vocal (2,85 kHz) sin tocar nunca la banda 4–10 kHz
 * (para preservar intacta la distinción castellana /s/ vs /θ/), reflexiones tempranas muy
 * sutiles de cabina, compresión 2:1 y volumen parejo con techo suave.
 */
object CinemaMaster {

    fun process(raw: FloatArray, sampleRate: Int, plan: RenderPlan): FloatArray {
        if (raw.isEmpty()) return raw
        var x = if (abs(plan.pitch - 1f) < 0.004f && abs(plan.endPitchShift) < 0.004f) {
            raw.copyOf()
        } else {
            stretchWithContour(raw, sampleRate, plan.pitch, plan.endPitchShift)
        }
        x = biquad(x, highPass(plan.highPassHz, sampleRate))
        if (plan.warmthDb > 0.05f) {
            x = biquad(x, peak(plan.warmthHz, 0.85f, plan.warmthDb * 0.6f, sampleRate))
        }
        if (plan.mudCutDb < -0.05f) {
            x = biquad(x, peak(380f, 1.2f, plan.mudCutDb, sampleRate))
        }
        if (abs(plan.presenceDb) > 0.05f) {
            x = biquad(x, peak(2850f, 0.95f, plan.presenceDb * 0.7f, sampleRate))
        }
        if (plan.velvetCutDb < -0.05f) {
            x = biquad(x, peak(3100f, 0.95f, plan.velvetCutDb, sampleRate))
        }
        if (plan.ambienceMix > 0.02f) {
            addStudioAmbience(x, sampleRate, plan.ambienceMix)
        }
        compress(x, sampleRate)
        level(x, plan.gainDb, plan.targetDbfs)
        fade(x, sampleRate)
        return x
    }

    /**
     * Relee el audio con interpolación cúbica aplicando un tono base y un contorno cosenoidal
     * suave en los últimos ~260 ms de habla activa (para que las preguntas suban con naturalidad
     * y las alertas/narraciones aterricen con firmeza).
     */
    private fun stretchWithContour(
        x: FloatArray,
        sampleRate: Int,
        basePitch: Float,
        endPitchShift: Float
    ): FloatArray {
        var peakVal = 0f
        for (v in x) peakVal = maxOf(peakVal, abs(v))
        val gate = peakVal * 0.04f
        var speechEnd = x.lastIndex
        if (gate > 0f) {
            while (speechEnd > 0 && abs(x[speechEnd]) < gate) {
                speechEnd--
            }
        }
        val contourLen = (0.26f * sampleRate).toInt().coerceAtLeast(1)
        val contourStart = (speechEnd - contourLen).coerceAtLeast(0)
        val hasContour = abs(endPitchShift) >= 0.004f && speechEnd > contourStart + sampleRate / 50

        val outList = FloatArray((x.size / basePitch * 1.15f).toInt().coerceAtLeast(1))
        var outCount = 0
        var pos = 0.0
        val lastIdx = x.lastIndex
        val invContourLen = if (hasContour) 1.0 / (speechEnd - contourStart) else 0.0

        while (pos < x.size - 1 && outCount < outList.size) {
            val k = pos.toInt()
            val t = (pos - k).toFloat()
            val a = x[(k - 1).coerceIn(0, lastIdx)]
            val b = x[k.coerceIn(0, lastIdx)]
            val c = x[(k + 1).coerceIn(0, lastIdx)]
            val d = x[(k + 2).coerceIn(0, lastIdx)]
            outList[outCount++] = b + 0.5f * t * (
                c - a + t * (2f * a - 5f * b + 4f * c - d + t * (3f * (b - c) + d - a))
                )

            var instPitch = basePitch.toDouble()
            if (hasContour && pos >= contourStart) {
                val u = ((pos - contourStart) * invContourLen).coerceIn(0.0, 1.0)
                // Rampa cosenoidal suave: 0 -> 1
                val shape = 0.5 * (1.0 - cos(PI * u))
                instPitch *= (1.0 + endPitchShift * shape)
            }
            pos += instPitch.coerceIn(0.65, 1.35)
        }
        return if (outCount == outList.size) outList else outList.copyOf(outCount)
    }

    /**
     * Reflexiones tempranas muy sutiles de cabina de doblaje (2 taps filtrados a ~3,5 kHz)
     * para aportar cuerpo cinematográfico sin colorear sibilantes /s/ ni /θ/.
     */
    private fun addStudioAmbience(x: FloatArray, sr: Int, amount: Float) {
        val d1 = (0.011f * sr).toInt().coerceAtLeast(1)
        val d2 = (0.019f * sr).toInt().coerceAtLeast(1)
        val g1 = 0.045f * amount.coerceIn(0f, 1f)
        val g2 = 0.028f * amount.coerceIn(0f, 1f)
        // Filtro paso bajo de 1 polo ~3,5 kHz para no enturbiar s/z
        val alpha = (1.0 - exp(-2.0 * PI * 3500.0 / sr)).toFloat()
        val dry = x.copyOf()
        var lp = 0f
        for (i in x.indices) {
            val s1 = if (i >= d1) dry[i - d1] else 0f
            val s2 = if (i >= d2) dry[i - d2] else 0f
            val refl = s1 * g1 + s2 * g2
            lp += alpha * (refl - lp)
            x[i] = dry[i] + lp
        }
    }

    private fun biquad(x: FloatArray, k: DoubleArray): FloatArray {
        val y = FloatArray(x.size)
        var x1 = 0.0; var x2 = 0.0; var y1 = 0.0; var y2 = 0.0
        for (i in x.indices) {
            val v = k[0] * x[i] + k[1] * x1 + k[2] * x2 - k[3] * y1 - k[4] * y2
            x2 = x1; x1 = x[i].toDouble(); y2 = y1; y1 = v
            y[i] = v.toFloat()
        }
        return y
    }

    private fun highPass(f: Float, sr: Int): DoubleArray {
        val w = 2 * PI * f / sr
        val al = sin(w) / (2 * 0.707)
        val a0 = 1 + al
        return doubleArrayOf((1 + cos(w)) / 2 / a0, -(1 + cos(w)) / a0, (1 + cos(w)) / 2 / a0, -2 * cos(w) / a0, (1 - al) / a0)
    }

    private fun peak(f: Float, q: Float, db: Float, sr: Int): DoubleArray {
        val g = 10.0.pow(db / 40.0)
        val w = 2 * PI * f / sr
        val al = sin(w) / (2 * q)
        val a0 = 1 + al / g
        return doubleArrayOf((1 + al * g) / a0, -2 * cos(w) / a0, (1 - al * g) / a0, -2 * cos(w) / a0, (1 - al / g) / a0)
    }

    /** Compresor 2:1 por encima del nivel medio de la frase. */
    private fun compress(x: FloatArray, sr: Int) {
        val threshold = rmsOfSpeech(x) * 1.25f
        if (threshold <= 0f) return
        val attack = exp(-1.0 / (0.006 * sr)).toFloat()
        val release = exp(-1.0 / (0.120 * sr)).toFloat()
        var env = 0f
        for (i in x.indices) {
            val a = abs(x[i])
            env = if (a > env) attack * env + (1 - attack) * a else release * env + (1 - release) * a
            if (env > threshold) x[i] *= sqrt(threshold / env)
        }
    }

    private fun level(x: FloatArray, gainDb: Float, targetDbfs: Float = -19f) {
        val rms = rmsOfSpeech(x)
        if (rms <= 1e-5f) return
        val target = 10f.pow((targetDbfs + gainDb) / 20f)
        val g = (target / rms).coerceAtMost(12f)
        for (i in x.indices) {
            val v = x[i] * g
            val a = abs(v)
            // Techo suave: nunca satura
            x[i] = if (a <= 0.80f) v else (if (v > 0) 1f else -1f) * (0.80f + 0.18f * (1f - exp(-(a - 0.80f) / 0.18f)))
        }
    }

    private fun rmsOfSpeech(x: FloatArray): Float {
        var peak = 0f
        for (v in x) peak = maxOf(peak, abs(v))
        val gate = peak * 0.03f
        var sum = 0.0
        var n = 0
        for (v in x) if (abs(v) > gate) { sum += v * v; n++ }
        return if (n == 0) 0f else sqrt(sum / n).toFloat()
    }

    private fun fade(x: FloatArray, sr: Int) {
        val n = minOf(sr / 200, x.size / 2)
        for (i in 0 until n) {
            val g = i.toFloat() / n
            x[i] *= g
            x[x.lastIndex - i] *= g
        }
    }

    fun db(v: Float): Float = 20f * log10(maxOf(v, 1e-9f))
}
