package com.vozcine.tts.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Estiramiento temporal sin cambiar el tono (WSOLA, Verhelst & Roelands 1993),
 * en Kotlin puro y sin conexión.
 *
 * Permite acelerar (p. ej. 1,5x o 2,0x) o ralentizar manteniendo intacta la articulación
 * natural que genera el motor neuronal (evita sílabas comidas al acortar lengthScale).
 */
object TimeStretchWsola {

    fun stretch(input: FloatArray, sampleRate: Int, speedRate: Float): FloatArray {
        if (input.isEmpty() || sampleRate <= 0 || abs(speedRate - 1f) < 0.01f) {
            return input.copyOf()
        }
        val rate = speedRate.coerceIn(0.5f, 3.0f)
        val winSize = ((0.030f * sampleRate).toInt() and 1.inv()).coerceAtLeast(64)
        val hs = winSize / 2
        val delta = (0.010f * sampleRate).toInt().coerceAtLeast(8)
        val n = input.size
        if (n < winSize + hs) {
            return input.copyOf()
        }

        val window = FloatArray(winSize) { i ->
            (0.5 * (1.0 - cos(2.0 * PI * i / winSize))).toFloat()
        }
        val outLen = max(winSize, (n / rate).roundToInt() + hs)
        val out = FloatArray(outLen)
        val norm = FloatArray(outLen)

        // Primera ventana
        for (i in 0 until winSize) {
            out[i] += input[i] * window[i]
            norm[i] += window[i]
        }
        var naturalNext = hs
        var sPos = hs
        val coarseStep = 4

        while (sPos + winSize <= outLen) {
            val target = (sPos * rate).roundToInt()
            val lo = max(0, target - delta)
            val hi = min(n - winSize, target + delta)
            if (lo > hi) break

            var refEnergy = 0.0
            for (i in 0 until winSize) {
                val v = input[naturalNext + i]
                refEnergy += v * v
            }

            var best = target.coerceIn(lo, hi)
            if (refEnergy > 1e-8 && hi > lo) {
                var bestScore = -2.0
                // Pasada gruesa (paso 4)
                var cand = lo
                while (cand <= hi) {
                    val sc = ncc(input, cand, naturalNext, winSize, refEnergy)
                    if (sc > bestScore) {
                        bestScore = sc
                        best = cand
                    }
                    cand += coarseStep
                }
                // Pasada fina (±4 muestras)
                val fLo = max(lo, best - coarseStep)
                val fHi = min(hi, best + coarseStep)
                for (c in fLo..fHi) {
                    val sc = ncc(input, c, naturalNext, winSize, refEnergy)
                    if (sc > bestScore) {
                        bestScore = sc
                        best = c
                    }
                }
            }

            for (i in 0 until winSize) {
                val w = window[i]
                out[sPos + i] += input[best + i] * w
                norm[sPos + i] += w
            }
            naturalNext = min(n - winSize, best + hs)
            sPos += hs
        }

        val actualEnd = min(outLen, sPos + hs)
        val result = FloatArray(actualEnd)
        for (i in 0 until actualEnd) {
            val w = norm[i]
            val v = if (w > 1e-3f) out[i] / w else out[i]
            result[i] = if (v.isFinite()) v else 0f
        }
        return result
    }

    private fun ncc(x: FloatArray, cand: Int, refStart: Int, winSize: Int, refEnergy: Double): Double {
        var dot = 0.0
        var energy = 0.0
        for (i in 0 until winSize) {
            val a = x[cand + i]
            val b = x[refStart + i]
            dot += a * b
            energy += a * a
        }
        return if (energy > 1e-8) dot / sqrt(energy * refEnergy) else -2.0
    }
}
