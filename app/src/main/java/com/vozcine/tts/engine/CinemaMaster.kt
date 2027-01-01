package com.vozcine.tts.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/** Acabado de estudio: tono, calidez, presencia, compresión suave y volumen parejo. */
object CinemaMaster {

    fun process(raw: FloatArray, sampleRate: Int, plan: RenderPlan): FloatArray {
        if (raw.isEmpty()) return raw
        var x = if (abs(plan.pitch - 1f) < 0.004f) raw.copyOf() else stretch(raw, plan.pitch)
        x = biquad(x, highPass(70f, sampleRate))
        if (plan.warmthDb > 0.05f) x = biquad(x, peak(210f, 0.8f, plan.warmthDb * 0.6f, sampleRate))
        if (plan.presenceDb > 0.05f) x = biquad(x, peak(3000f, 0.9f, plan.presenceDb * 0.7f, sampleRate))
        compress(x, sampleRate)
        level(x, plan.gainDb)
        fade(x, sampleRate)
        return x
    }

    /** Relee el audio más despacio (tono y timbre más graves). Interpolación cúbica. */
    private fun stretch(x: FloatArray, pitch: Float): FloatArray {
        val n = (x.size / pitch).toInt().coerceAtLeast(1)
        val out = FloatArray(n)
        for (i in 0 until n) {
            val pos = i.toDouble() * pitch
            val k = pos.toInt()
            val t = (pos - k).toFloat()
            val a = x[(k - 1).coerceIn(0, x.lastIndex)]
            val b = x[k.coerceIn(0, x.lastIndex)]
            val c = x[(k + 1).coerceIn(0, x.lastIndex)]
            val d = x[(k + 2).coerceIn(0, x.lastIndex)]
            out[i] = b + 0.5f * t * (c - a + t * (2f * a - 5f * b + 4f * c - d + t * (3f * (b - c) + d - a)))
        }
        return out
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

    private fun level(x: FloatArray, gainDb: Float) {
        val rms = rmsOfSpeech(x)
        if (rms <= 1e-5f) return
        val target = 10f.pow((-19f + gainDb) / 20f)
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
