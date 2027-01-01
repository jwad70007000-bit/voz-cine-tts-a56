package com.vozcine.tts.engine

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Selector de la mejor toma:
 * - Premia limpieza armónica (HNR proxy) y melodía interna viva
 * - Descarta/penaliza tomas demasiado cortas para su número de fonemas (sílabas comidas)
 * - Penaliza finales débiles, saltos bruscos (temblor), clics y caídas graves < 143 Hz
 */
object TakeScorer {

    fun score(
        raw: FloatArray,
        sampleRate: Int,
        phonemeCount: Int = 0,
        targetPitch: Float = 1f,
        lengthScale: Float = 1f
    ): Float {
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
        val f0Pos = ArrayList<Float>(frameCount)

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
                hnrCount++
                f0s.add((sampleRate.toFloat() / bestLag) * targetPitch)
                f0Pos.add(idx.toFloat() / max(1, frameCount - 1))
            }
        }
        if (hnrCount == 0) return -50f
        val meanHnr = (hnrSum / hnrCount).toFloat()

        // Penalizar saltos bruscos de tono entre tramas (temblor/inestabilidad)
        var tremorPenalty = 0f
        val ln2 = ln(2.0)
        if (f0s.size >= 3) {
            var bigJumps = 0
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
        val rmsAll = sqrt(sumSq / raw.size).toFloat() + 1e-9f
        val clickPenalty = max(0f, ((peak / rmsAll) - 10f) * 0.25f)

        // 1. Duración activa mínima según fonemas (evita sílabas comidas)
        val (aStart, aEnd) = estimateActiveBounds(raw, sampleRate)
        val activeSec = max(0f, (aEnd - aStart).toFloat() / sampleRate)
        var durPenalty = 0f
        if (phonemeCount >= 8) {
            val minExpected = phonemeCount * 0.038f * lengthScale
            if (activeSec < minExpected) {
                durPenalty = 30f + 50f * (minExpected - activeSec)
            }
        }

        // 2. Salud de la sílaba final (últimos 200 ms activos)
        val tailLen = (0.200f * sampleRate).toInt()
        val tailStart = max(aStart, aEnd - tailLen)
        val tailRms = rmsRange(raw, tailStart, aEnd + 1)
        val spRms = rmsOfSpeech(raw, aStart, aEnd + 1) + 1e-9f
        val tailRatio = tailRms / spRms
        val tailPenalty = if (tailRatio < 0.14f) 12f * (0.14f - tailRatio) / 0.14f else 0f

        // 3. Suelo de F0 en el final (rechaza caídas graves/masculinas < 143 Hz)
        val f0Sm = median3(f0s)
        var tailMinF0 = Float.POSITIVE_INFINITY
        for (i in f0Sm.indices) {
            if (f0Pos[i] >= 0.65f && f0Sm[i] < tailMinF0) {
                tailMinF0 = f0Sm[i]
            }
        }
        val tailF0Penalty = if (tailMinF0.isFinite() && tailMinF0 < 143f) {
            1.5f * (143f - tailMinF0)
        } else 0f

        // 4. Premio suave por melodía interna viva (evita tomas planas)
        var melBonus = 0f
        if (f0Sm.size >= 5) {
            val med = f0Sm.sorted()[f0Sm.size / 2]
            var varSum = 0.0
            for (f in f0Sm) {
                val st = 12.0 * ln((f / med).toDouble()) / ln2
                varSum += st * st
            }
            val melSt = sqrt(varSum / f0Sm.size).toFloat()
            melBonus = 1.2f * min(melSt, 3.2f) - 0.8f * max(0f, melSt - 3.6f)
        }

        return meanHnr - tremorPenalty - clickPenalty - durPenalty - tailPenalty - tailF0Penalty + melBonus
    }

    internal fun estimateActiveBounds(raw: FloatArray, sampleRate: Int): Pair<Int, Int> {
        if (raw.isEmpty()) return 0 to 0
        val win = max(16, (0.010f * sampleRate).toInt())
        val nWin = raw.size / win
        if (nWin == 0) return 0 to raw.lastIndex
        val ens = FloatArray(nWin)
        var mx = 0f
        for (w in 0 until nWin) {
            val start = w * win
            var sum = 0.0
            for (k in 0 until win) {
                val v = raw[start + k]
                sum += v * v
            }
            val e = (sum / win).toFloat()
            ens[w] = e
            if (e > mx) mx = e
        }
        if (mx <= 1e-10f) return 0 to 0
        val thr = mx * 0.002f
        var first = -1
        var last = -1
        for (w in 0 until nWin) {
            if (ens[w] > thr) {
                if (first < 0) first = w
                last = w
            }
        }
        if (first < 0) return 0 to 0
        return (first * win) to min(raw.lastIndex, (last + 1) * win)
    }

    internal fun median3(arr: List<Float>): FloatArray {
        val out = FloatArray(arr.size)
        for (i in arr.indices) {
            out[i] = if (i == 0 || i == arr.lastIndex) {
                arr[i]
            } else {
                val a = arr[i - 1]; val b = arr[i]; val c = arr[i + 1]
                max(min(a, b), min(max(a, b), c))
            }
        }
        return out
    }

    private fun rmsRange(x: FloatArray, from: Int, toExclusive: Int): Float {
        val lo = from.coerceIn(0, x.size)
        val hi = toExclusive.coerceIn(lo, x.size)
        if (hi <= lo) return 0f
        var sum = 0.0
        for (i in lo until hi) sum += x[i] * x[i]
        return sqrt(sum / (hi - lo)).toFloat()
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
}
