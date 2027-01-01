package com.vozcine.tts.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Acabado seco y cercano (micrófono a un palmo, sin eco en ningún modo):
 * - Margen de 60 ms antes y después del habla para proteger sílabas iniciales/finales
 * - Entonación suave dentro de la frase sobre palabras clave + suelo protector de F0 >= 149 Hz
 * - Filtro paso alto (90 Hz), calidez firme (180 Hz), recorte anti-caja (400 Hz, -2,4 dB)
 *   y suavizado sutil (3,15 kHz, tope -1,0 dB) sin tocar nunca la banda 4–10 kHz (/s/ vs /θ/)
 * - Dinámica con puerta: protege sílabas átonas/finales sin levantar nunca colas ni silencio
 */
object CinemaMaster {

    fun process(raw: FloatArray, sampleRate: Int, plan: RenderPlan): FloatArray {
        if (raw.isEmpty()) return raw

        // 1. Prosodia con TD-PSOLA (conserva timbre y consonantes sordas /s/ vs /θ/)
        var x = ProsodyPsola.process(raw, sampleRate, plan)

        // 2. Cambio de velocidad con WSOLA sin tocar el tono ni acortar lengthScale
        if (abs(plan.timeStretchRate - 1f) >= 0.01f) {
            x = TimeStretchWsola.stretch(x, sampleRate, plan.timeStretchRate)
        }

        // 3 ms de suavizado en el borde crudo antes de añadir márgenes
        applyEdgeTaper(x, min(max(1, (0.003f * sampleRate).toInt()), x.size / 4))

        // Margen de 60 ms al principio y al final antes de filtros y fundido exterior
        val padN = (plan.padMs * sampleRate / 1000f).toInt().coerceAtLeast(0)
        if (padN > 0) {
            val padded = FloatArray(x.size + padN * 2)
            System.arraycopy(x, 0, padded, padN, x.size)
            x = padded
        }

        // EQ seca y cercana (sin ambiente de sala en ningún modo)
        x = biquad(x, highPass(plan.highPassHz, sampleRate))
        if (plan.warmthDb > 0.05f) {
            x = biquad(x, peak(plan.warmthHz, plan.warmthQ, plan.warmthDb, sampleRate))
        }
        if (plan.mudCutDb < -0.05f) {
            x = biquad(x, peak(plan.mudHz, plan.mudQ, plan.mudCutDb, sampleRate))
        }
        if (abs(plan.presenceDb) > 0.05f) {
            x = biquad(x, peak(2850f, 0.95f, plan.presenceDb * 0.7f, sampleRate))
        }
        if (plan.velvetCutDb < -0.05f) {
            val velDb = plan.velvetCutDb.coerceAtLeast(-1.0f) // tope estricto: nunca menos de -1,0 dB
            x = biquad(x, peak(plan.velvetHz, plan.velvetQ, velDb, sampleRate))
        }

        // Variación natural de energía entre palabras (realce en foco y ligero alivio en átonas)
        applyWordEnergyDynamics(x, sampleRate, plan.focusPositions, plan.focusBoostDb, plan.wordEnergyDepthDb)

        // Dinámica con puerta más respetuosa con los matices de energía entre palabras
        gatedDynamics(x, sampleRate)

        level(x, plan.gainDb, plan.targetDbfs)

        // Fundido exterior de 15 ms dentro del margen de 60 ms
        applyEdgeTaper(x, min(max(1, (0.015f * sampleRate).toInt()), x.size / 4))
        return x
    }

    private fun applyWordEnergyDynamics(
        x: FloatArray,
        sr: Int,
        focusPositions: List<Float>,
        boostDb: Float,
        depthDb: Float
    ) {
        if ((focusPositions.isEmpty() || boostDb <= 0.05f) && depthDb <= 0.05f) return
        if (x.size < sr / 10) return
        val (aStart, aEnd) = TakeScorer.estimateActiveBounds(x, sr)
        val span = aEnd - aStart
        if (span < (0.25f * sr).toInt()) return
        val halfW = (0.130f * sr).toInt().coerceAtLeast(1)

        if (depthDb > 0.05f && focusPositions.isNotEmpty()) {
            val baseLin = 10.0.pow(-depthDb / 20.0).toFloat()
            val peakLin = 10.0.pow(boostDb / 20.0).toFloat()
            val gains = FloatArray(x.size) { i -> if (i in aStart until aEnd) baseLin else 1f }
            for (fp in focusPositions) {
                val center = aStart + (span * fp).toInt()
                val lo = max(aStart, center - halfW)
                val hi = min(aEnd, center + halfW)
                val len = hi - lo
                if (len <= 1) continue
                for (i in 0 until len) {
                    val u = -1.0 + 2.0 * i / (len - 1)
                    val bell = (0.5 * (1.0 + cos(PI * u))).toFloat()
                    val g = baseLin + (peakLin - baseLin) * bell
                    if (g > gains[lo + i]) gains[lo + i] = g
                }
            }
            for (i in x.indices) x[i] *= gains[i]
        } else if (focusPositions.isNotEmpty() && boostDb > 0.05f) {
            val peakGain = (10.0.pow(boostDb / 20.0) - 1.0).toFloat()
            for (fp in focusPositions) {
                val center = aStart + (span * fp).toInt()
                val lo = max(0, center - halfW)
                val hi = min(x.size, center + halfW)
                val len = hi - lo
                if (len <= 1) continue
                for (i in 0 until len) {
                    val u = -1.0 + 2.0 * i / (len - 1)
                    val bell = (0.5 * (1.0 + cos(PI * u))).toFloat()
                    x[lo + i] *= (1f + peakGain * bell)
                }
            }
        }
    }

    /**
     * Dinámica con puerta suave (respetuosa con los contrastes de energía entre palabras):
     * - Por encima de 1,55× RMS: compresión suave
     * - En banda de sílabas débiles/átonas [0,10×..0,50× RMS]: apoyo suave sin rizado
     * - Por debajo de 0,030× RMS: expansor suave descendente (nunca levanta colas ni silencio)
     */
    private fun gatedDynamics(x: FloatArray, sr: Int) {
        val rms = rmsOfSpeech(x, 0, x.size)
        if (rms <= 1e-5f) return
        val thrHi = rms * 1.55f
        val thrWeakLo = rms * 0.10f
        val thrWeakHi = rms * 0.50f
        val thrNoise = rms * 0.030f
        val attSq = exp(-1.0 / (0.018 * sr)).toFloat()
        val relSq = exp(-1.0 / (0.090 * sr)).toFloat()
        val gAlpha = exp(-1.0 / (0.025 * sr)).toFloat()
        var envSq = 0f
        var gSmooth = 1f
        for (i in x.indices) {
            val a = abs(x[i])
            val aSq = a * a
            envSq = if (aSq > envSq) attSq * envSq + (1f - attSq) * aSq else relSq * envSq + (1f - relSq) * aSq
            val env = sqrt(envSq)
            val targetGain = when {
                env > thrHi -> (thrHi / env).pow(0.30f)
                env in thrWeakLo..thrWeakHi -> {
                    val u = (env - thrWeakLo) / (thrWeakHi - thrWeakLo)
                    1f + 0.22f * sin(PI * u).toFloat()
                }
                env < thrNoise -> {
                    val ratio = (env / max(thrNoise, 1e-9f)).coerceIn(0f, 1f)
                    max(0.35f, sqrt(ratio))
                }
                else -> 1f
            }
            gSmooth = gAlpha * gSmooth + (1f - gAlpha) * targetGain
            x[i] *= gSmooth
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

    private fun level(x: FloatArray, gainDb: Float, targetDbfs: Float = -19f) {
        val rms = rmsOfSpeech(x, 0, x.size)
        if (rms <= 1e-5f) return
        val target = 10f.pow((targetDbfs + gainDb) / 20f)
        val g = (target / rms).coerceAtMost(12f)
        for (i in x.indices) {
            val v = x[i] * g
            val a = abs(v)
            x[i] = if (a <= 0.80f) v else (if (v > 0) 1f else -1f) * (0.80f + 0.18f * (1f - exp(-(a - 0.80f) / 0.18f)))
        }
    }

    private fun rmsOfSpeech(x: FloatArray, from: Int, toExclusive: Int): Float {
        val lo = from.coerceIn(0, x.size)
        val hi = toExclusive.coerceIn(lo, x.size)
        var peak = 0f
        for (i in lo until hi) peak = max(peak, abs(x[i]))
        val gate = peak * 0.03f
        var sum = 0.0
        var n = 0
        for (i in lo until hi) {
            val v = x[i]
            if (abs(v) > gate) { sum += v * v; n++ }
        }
        return if (n == 0) 0f else sqrt(sum / n).toFloat()
    }

    private fun applyEdgeTaper(x: FloatArray, n: Int) {
        if (n <= 0) return
        for (i in 0 until n) {
            val g = i.toFloat() / n
            x[i] *= g
            x[x.lastIndex - i] *= g
        }
    }

    fun db(v: Float): Float = 20f * log10(maxOf(v, 1e-9f))
}
