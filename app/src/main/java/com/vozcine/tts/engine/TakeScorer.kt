package com.vozcine.tts.engine

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Selector rápido de la toma más limpia y estable (proxy de HNR por autocorrelación
 * menos penalización por saltos bruscos de tono y clics impulsivos).
 */
object TakeScorer {

    fun score(raw: FloatArray, sampleRate: Int): Float {
        val frameLen = (0.032f * sampleRate).toInt().coerceAtLeast(64)
        val hop = (0.016f * sampleRate).toInt().coerceAtLeast(32)
        val minLag = (sampleRate / 340f).toInt().coerceAtLeast(1)
        val maxLag = (sampleRate / 85f).toInt().coerceAtMost(frameLen - 1)
        if (raw.size < frameLen + hop || maxLag <= minLag) return -100f

        val frameCount = (raw.size - frameLen) / hop
        val energies = FloatArray(frameCount)
        var maxEnergy = 0f
        for (idx in 0 until frameCount) {
            val start = idx * hop
            var sum = 0.0
            for (k in 0 until frameLen) {
                val v = raw[start + k]
                sum += v * v
            }
            val e = (sum / frameLen).toFloat()
            energies[idx] = e
            if (e > maxEnergy) maxEnergy = e
        }
        if (maxEnergy < 1e-8f) return -100f

        val sorted = energies.copyOf().also { it.sort() }
        val threshold = max(1e-6f, sorted[frameCount / 2])

        var hnrSum = 0.0
        var hnrCount = 0
        val f0s = ArrayList<Float>(frameCount)

        for (idx in 0 until frameCount) {
            if (energies[idx] < threshold) continue
            val start = idx * hop
            var mean = 0.0
            for (k in 0 until frameLen) mean += raw[start + k]
            mean /= frameLen

            var e0 = 0.0
            for (k in 0 until frameLen) {
                val d = raw[start + k] - mean
                e0 += d * d
            }
            if (e0 <= 1e-10) continue

            var bestR = 0.0
            var bestLag = minLag
            for (lag in minLag until maxLag) {
                var corr = 0.0
                val limit = frameLen - lag
                for (k in 0 until limit) {
                    val a = raw[start + k] - mean
                    val b = raw[start + k + lag] - mean
                    corr += a * b
                }
                val r = corr / e0
                if (r > bestR) {
                    bestR = r
                    bestLag = lag
                }
            }
            if (bestR > 0.35) {
                val rc = min(0.995, bestR)
                hnrSum += 10.0 * log10(rc / (1.0 - rc))
                f0s.add(sampleRate.toFloat() / bestLag)
            }
        }
        if (hnrCount == 0 && f0s.isEmpty()) return -50f
        hnrCount = f0s.size
        val meanHnr = (hnrSum / hnrCount).toFloat()

        // Penalizar saltos bruscos de tono entre tramas (temblor/inestabilidad)
        var tremorPenalty = 0f
        if (f0s.size >= 3) {
            var bigJumps = 0
            val ln2 = ln(2.0)
            for (i in 1 until f0s.size) {
                val stDiff = abs(12.0 * ln((f0s[i] / f0s[i - 1]).toDouble()) / ln2)
                if (stDiff > 3.5) bigJumps++
            }
            tremorPenalty = 1.5f * (bigJumps.toFloat() / (f0s.size - 1))
        }

        // Penalizar clics (factor de cresta extremo)
        var sumSq = 0.0
        var peak = 0f
        for (v in raw) {
            sumSq += v * v
            val a = abs(v)
            if (a > peak) peak = a
        }
        val rms = sqrt(sumSq / raw.size).toFloat() + 1e-9f
        val crest = peak / rms
        val clickPenalty = max(0f, (crest - 10f) * 0.25f)

        return meanHnr - tremorPenalty - clickPenalty
    }
}
