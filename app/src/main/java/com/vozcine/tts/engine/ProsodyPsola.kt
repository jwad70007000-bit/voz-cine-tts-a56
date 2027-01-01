package com.vozcine.tts.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Modificación prosódica TD-PSOLA en Kotlin puro (conserva el timbre y las formantes):
 * - Estimación de F0 con YIN (CMNDF) + interpolación parabólica (salto 5 ms, ventana 25 ms)
 * - Marcas glóticas de polaridad consistente sobre señal paso-bajo fase cero (<= 700 Hz)
 * - Expansión logarítmica de la curva de tono alrededor de la mediana de la frase (25–45 %)
 * - Subida melódica en palabras clave, enumeraciones (comas), exclamaciones y preguntas reales
 * - Micro-ritmo natural en tramos sonoros manteniendo intactas las consonantes sordas (/s/, /θ/…)
 * - Suelo protector suave >= 145 Hz y techo anti-caricatura
 */
object ProsodyPsola {

    fun process(raw: FloatArray, sampleRate: Int, plan: RenderPlan): FloatArray {
        if (raw.size < (0.08f * sampleRate).toInt() || sampleRate <= 0) return raw.copyOf()

        val (f0Frames, hop, win) = yinF0Track(raw, sampleRate)
        if (f0Frames.isEmpty()) return raw.copyOf()

        val voicedList = ArrayList<Float>(f0Frames.size)
        for (f in f0Frames) if (f > 0f) voicedList.add(f)
        if (voicedList.size < 5) return raw.copyOf()
        voicedList.sort()
        val f0Med = voicedList[voicedList.size / 2]

        val (aStart, aEnd) = TakeScorer.estimateActiveBounds(raw, sampleRate)
        val lpK = lowPassCoefficients(700.0, sampleRate)
        val xLp = zeroPhaseBiquad(raw, lpK)

        // Islas sonoras
        val islands = ArrayList<IntRange>()
        val nF = f0Frames.size
        var i = 0
        val minIslandSamples = (0.025f * sampleRate).toInt()
        val mergeGap = (0.008f * sampleRate).toInt()
        while (i < nF) {
            if (f0Frames[i] > 0f) {
                var j = i
                while (j < nF && f0Frames[j] > 0f) j++
                val sIdx = max(0, (i * hop + win * 0.25f).toInt())
                val eIdx = min(raw.size, ((j - 1) * hop + win * 0.75f).toInt())
                if (eIdx - sIdx >= minIslandSamples) {
                    if (islands.isNotEmpty() && sIdx < islands.last().last + mergeGap) {
                        val prev = islands.removeAt(islands.lastIndex)
                        islands.add(prev.first..max(prev.last, eIdx))
                    } else {
                        islands.add(sIdx..eIdx)
                    }
                }
                i = j
            } else {
                i++
            }
        }
        if (islands.isEmpty()) return raw.copyOf()

        fun f0AtSample(pos: Double): Float {
            val fi = ((pos - win * 0.5) / hop).roundToInt().coerceIn(0, nF - 1)
            if (f0Frames[fi] > 0f) return f0Frames[fi]
            for (d in 1..7) {
                if (fi - d >= 0 && f0Frames[fi - d] > 0f) return f0Frames[fi - d]
                if (fi + d < nF && f0Frames[fi + d] > 0f) return f0Frames[fi + d]
            }
            return f0Med
        }

        val cfN = max(1, (0.005f * sampleRate).toInt())
        val pieces = ArrayList<FloatArray>(islands.size * 2 + 1)
        var totalLen = 0
        var cursor = 0

        for (island in islands) {
            val sIdx = island.first
            val eIdx = island.last
            if (sIdx > cursor) {
                val unvoiced = raw.copyOfRange(cursor, sIdx)
                pieces.add(unvoiced)
                totalLen += unvoiced.size
            }

            val marks = findPitchMarks(xLp, sIdx, eIdx, f0Frames, hop, win, sampleRate)
            if (marks.size < 3) {
                val passthrough = raw.copyOfRange(sIdx, eIdx)
                pieces.add(passthrough)
                totalLen += passthrough.size
                cursor = eIdx
                continue
            }

            val mF0 = FloatArray(marks.size) { idx -> f0AtSample(marks[idx].toDouble()) }
            val islandLen = eIdx - sIdx
            val maxOutLen = (islandLen * 1.25f).toInt() + (0.02f * sampleRate).toInt()
            val yIsl = FloatArray(maxOutLen)
            val normIsl = FloatArray(maxOutLen)

            val minPeriod = max(1, (sampleRate / 360f).toInt())
            val maxPeriod = (sampleRate / 75f).toInt()

            var tAna = sIdx.toDouble()
            var tSyn = 0.0
            while (tAna < eIdx - 1 && tSyn.toInt() < maxOutLen) {
                val mIdx = nearestMarkIndex(marks, tAna)
                val mk = marks[mIdx]
                val origF0 = mF0[mIdx]
                val periodA = (sampleRate / origF0).roundToInt().coerceIn(minPeriod, maxPeriod)

                val tgtF0 = computeTargetF0(tAna, origF0.toDouble(), f0Med.toDouble(), aStart, aEnd, sampleRate, plan)
                val t0Syn = sampleRate / max(tgtF0, 75.0)
                val durScale = computeMicroRhythm(tAna, aStart, aEnd, sampleRate, plan)

                val half = periodA
                val outCenter = tSyn.roundToInt()
                var srcLo = max(0, mk - half)
                var srcHi = min(raw.size, mk + half + 1)
                var dstLo = outCenter + (srcLo - mk)
                var dstHi = outCenter + (srcHi - mk)
                if (dstLo < 0) {
                    srcLo += -dstLo
                    dstLo = 0
                }
                if (dstHi > maxOutLen) {
                    srcHi -= (dstHi - maxOutLen)
                    dstHi = maxOutLen
                }
                if (srcHi > srcLo && dstHi > dstLo) {
                    val count = srcHi - srcLo
                    val invHalf = PI / max(1, half)
                    for (k in 0 until count) {
                        val offset = (srcLo + k) - mk
                        val ww = (0.5 * (1.0 + cos(offset * invHalf))).toFloat()
                        yIsl[dstLo + k] += raw[srcLo + k] * ww
                        normIsl[dstLo + k] += ww
                    }
                }

                tSyn += t0Syn
                tAna += t0Syn / durScale.coerceIn(0.85, 1.18)
            }

            val outLen = tSyn.roundToInt().coerceIn(1, maxOutLen)
            val yOut = FloatArray(outLen)
            for (k in 0 until outLen) {
                val nm = normIsl[k]
                yOut[k] = if (nm > 1e-3f) yIsl[k] / nm else yIsl[k]
            }
            val headCheck = min(cfN, min(outLen, islandLen))
            for (k in 0 until headCheck) {
                if (normIsl[k] <= 1e-3f) yOut[k] = raw[sIdx + k]
            }

            // Fundido cruzado de 5 ms en bordes de isla sonora
            val cf = min(cfN, min(outLen / 3, islandLen / 3))
            if (cf > 1) {
                val invCf = 1f / (cf - 1)
                for (k in 0 until cf) {
                    val r = k * invCf
                    yOut[k] = raw[sIdx + k] * (1f - r) + yOut[k] * r
                    val tailIdx = outLen - cf + k
                    yOut[tailIdx] = yOut[tailIdx] * (1f - r) + raw[eIdx - cf + k] * r
                }
            }

            pieces.add(yOut)
            totalLen += outLen
            cursor = eIdx
        }

        if (cursor < raw.size) {
            val tail = raw.copyOfRange(cursor, raw.size)
            pieces.add(tail)
            totalLen += tail.size
        }

        val result = FloatArray(totalLen)
        var pos = 0
        for (p in pieces) {
            System.arraycopy(p, 0, result, pos, p.size)
            pos += p.size
        }
        for (k in result.indices) {
            if (!result[k].isFinite()) result[k] = 0f
        }
        return result
    }

    internal fun computeTargetF0(
        pos: Double,
        origF0: Double,
        f0Med: Double,
        aStart: Int,
        aEnd: Int,
        sampleRate: Int,
        plan: RenderPlan
    ): Double {
        val span = max(1.0, (aEnd - aStart).toDouble())
        var expand = plan.contourExpand.toDouble()
        if (plan.isDialogue) expand += 0.06
        val basePitch = plan.pitch.toDouble()

        // 1. Expansión logarítmica de la curva natural alrededor de la mediana
        val ratioNat = (origF0 / max(f0Med, 1e-3)).coerceIn(0.5, 2.0)
        var f0Tgt = f0Med * ratioNat.pow(1.0 + expand) * basePitch

        // 2. Realce en palabras clave
        if (plan.focusPositions.isNotEmpty() && plan.focusPitchLift >= 0.004f) {
            val halfFw = 0.140 * sampleRate
            var fAdd = 0.0
            for (fp in plan.focusPositions) {
                val fc = aStart + span * fp
                val dist = abs(pos - fc)
                if (dist < halfFw) {
                    val bell = 0.5 * (1.0 + cos(PI * dist / halfFw))
                    if (bell > fAdd) fAdd = bell
                }
            }
            f0Tgt *= (1.0 + plan.focusPitchLift * fAdd)
        }

        // 3. Enumeraciones: ligera subida suspensiva antes de cada coma
        if (plan.commaPositions.isNotEmpty() && plan.commaPitchLift >= 0.004f) {
            val halfCw = 0.110 * sampleRate
            var cAdd = 0.0
            for (cp in plan.commaPositions) {
                val cc = aStart + span * cp - 0.060 * sampleRate
                val dist = abs(pos - cc)
                if (dist < halfCw) {
                    val bell = 0.5 * (1.0 + cos(PI * dist / halfCw))
                    if (bell > cAdd) cAdd = bell
                }
            }
            f0Tgt *= (1.0 + plan.commaPitchLift * cAdd)
        }

        // 4. Exclamaciones: empuje energético en la primera mitad
        if (plan.isExclamation) {
            val exBoost = 0.065 + 0.04 * (expand / 0.45).coerceIn(0.0, 1.0)
            val u = ((pos - aStart) / span).coerceIn(0.0, 1.0)
            if (u <= 0.65) {
                f0Tgt *= (1.0 + exBoost * sin(PI * u / 0.65))
            }
        }

        // 5. Preguntas: subida real anclada a la mediana de la frase (total vs parcial)
        val anchor = f0Med * basePitch
        if (plan.isYesNoQuestion) {
            val tailLen = 0.460 * sampleRate
            val tailStart = max(aStart.toDouble(), aEnd - tailLen)
            if (pos >= tailStart) {
                val u = ((pos - tailStart) / max(1.0, aEnd - tailStart)).coerceIn(0.0, 1.0)
                val rise = 0.24 + 0.08 * (expand / 0.45).coerceIn(0.0, 1.0)
                val targetRise = anchor * (1.0 + rise * u.pow(1.2))
                val blend = 0.5 * (1.0 - cos(PI * min(1.0, u * 1.4)))
                f0Tgt = max(f0Tgt, f0Tgt * (1.0 - blend) + targetRise * blend)
            }
        } else if (plan.isWhQuestion) {
            val headLen = min(0.240 * sampleRate, span * 0.35)
            if (pos <= aStart + headLen) {
                val u = ((pos - aStart) / max(1.0, headLen)).coerceIn(0.0, 1.0)
                f0Tgt *= (1.0 + 0.07 * sin(PI * u))
            }
            val tailLen = 0.400 * sampleRate
            val tailStart = max(aStart.toDouble(), aEnd - tailLen)
            if (pos >= tailStart) {
                val u = ((pos - tailStart) / max(1.0, aEnd - tailStart)).coerceIn(0.0, 1.0)
                val rise = 0.15 + 0.06 * (expand / 0.45).coerceIn(0.0, 1.0)
                val targetRise = anchor * (1.0 + rise * u.pow(1.2))
                val blend = 0.5 * (1.0 - cos(PI * min(1.0, u * 1.4)))
                f0Tgt = max(f0Tgt, f0Tgt * (1.0 - blend) + targetRise * blend)
            }
        }

        // 6. Suelo protector suave (>= 145 Hz) y techo anti-caricatura
        val floorHz = plan.minTailF0Hz.toDouble().coerceAtLeast(140.0)
        val knee = 14.0
        if (f0Tgt < floorHz + knee) {
            if (f0Tgt <= floorHz - knee) {
                f0Tgt = floorHz
            } else {
                val x = (f0Tgt - floorHz) / knee
                f0Tgt = max(floorHz, floorHz + knee * (0.5 * (x + sqrt(x * x + 0.20))))
            }
        }
        val ceilHz = min(310.0, f0Med * 1.48)
        f0Tgt = min(ceilHz, f0Tgt)

        // 7. Límite de razón local (hasta 1.85 solo para rescatar finales muy graves < 145 Hz)
        val maxRatio = if (origF0 < floorHz) 1.85 else if (plan.isYesNoQuestion || plan.isWhQuestion) 1.48 else 1.38
        val ratio = (f0Tgt / max(origF0, 1e-3)).coerceIn(0.80, maxRatio)
        var result = origF0 * ratio
        if (result < floorHz) {
            result = min(origF0 * 1.85, floorHz)
        }
        return result
    }

    private fun computeMicroRhythm(
        pos: Double,
        aStart: Int,
        aEnd: Int,
        sampleRate: Int,
        plan: RenderPlan
    ): Double {
        val depth = plan.microRhythmDepth.toDouble()
        if (depth <= 0.005) return 1.0
        val span = max(1.0, (aEnd - aStart).toDouble())
        var bestFocus = 0.0
        val halfFw = 0.140 * sampleRate
        for (fp in plan.focusPositions) {
            val fc = aStart + span * fp
            val dist = abs(pos - fc)
            if (dist < halfFw) {
                val b = 0.5 * (1.0 + cos(PI * dist / halfFw))
                if (b > bestFocus) bestFocus = b
            }
        }
        var prePause = 0.0
        val ppLen = 0.180 * sampleRate
        if (pos >= aEnd - ppLen) {
            prePause = ((pos - (aEnd - ppLen)) / ppLen).coerceIn(0.0, 1.0)
        }
        val lenBoost = max(bestFocus, prePause * 0.85)
        return 1.0 + depth * (lenBoost - 0.35 * (1.0 - lenBoost))
    }

    private data class YinTrack(val f0: FloatArray, val hop: Int, val win: Int)

    private fun yinF0Track(x: FloatArray, sr: Int): YinTrack {
        val hop = max(1, (0.005f * sr).toInt())
        val win = max(64, (0.030f * sr).toInt())
        val minLag = max(4, (sr / 360f).toInt())
        val maxLag = min(win - 1, (sr / 75f).toInt())
        if (x.size < win + maxLag + 2 || maxLag <= minLag) return YinTrack(FloatArray(0), hop, win)

        val (aStart, aEnd) = TakeScorer.estimateActiveBounds(x, sr)
        val spRms = if (aEnd > aStart) rmsSpeech(x, aStart, aEnd + 1) else rmsSpeech(x, 0, x.size)
        val eThrMain = max(1e-10, (spRms * 0.08) * (spRms * 0.08))
        val eThrTail = max(1e-10, (spRms * 0.04) * (spRms * 0.04))
        val tailThresholdSample = aStart + ((aEnd - aStart) * 0.70f).toInt()

        val nFrames = (x.size - win - maxLag) / hop + 1
        val f0 = FloatArray(nFrames)
        val cmndf = DoubleArray(maxLag + 1)

        for (fi in 0 until nFrames) {
            val st = fi * hop
            var eSum = 0.0
            for (k in 0 until win) {
                val v = x[st + k]
                eSum += v * v
            }
            val thr = if (st + win / 2 >= tailThresholdSample) eThrTail else eThrMain
            if (eSum / win < thr) continue

            cmndf[0] = 1.0
            var runningSum = 0.0
            for (tau in 1..maxLag) {
                var diffSum = 0.0
                for (k in 0 until win) {
                    val d = (x[st + k] - x[st + k + tau]).toDouble()
                    diffSum += d * d
                }
                runningSum += diffSum
                cmndf[tau] = if (runningSum > 1e-12) diffSum * tau / runningSum else 1.0
            }

            var bestTau = -1
            var tau = minLag
            while (tau < maxLag) {
                if (cmndf[tau] < 0.18) {
                    while (tau + 1 < maxLag && cmndf[tau + 1] < cmndf[tau]) tau++
                    bestTau = tau
                    break
                }
                tau++
            }
            if (bestTau < 0) {
                var minVal = Double.POSITIVE_INFINITY
                var minIdx = minLag
                for (t in minLag until maxLag) {
                    if (cmndf[t] < minVal) {
                        minVal = cmndf[t]
                        minIdx = t
                    }
                }
                if (minVal < 0.28) bestTau = minIdx
            }
            if (bestTau > 0) {
                val tauInterp = if (bestTau in minLag until maxLag) {
                    val y0 = cmndf[bestTau - 1]
                    val y1 = cmndf[bestTau]
                    val y2 = cmndf[bestTau + 1]
                    val denom = 2.0 * (y0 - 2.0 * y1 + y2)
                    val shift = if (abs(denom) > 1e-12) ((y0 - y2) / denom).coerceIn(-0.5, 0.5) else 0.0
                    bestTau + shift
                } else {
                    bestTau.toDouble()
                }
                f0[fi] = (sr / max(tauInterp, 1.0)).toFloat()
            }
        }

        // Puentes cortos de 1 trama
        for (i in 1 until nFrames - 1) {
            if (f0[i] == 0f && f0[i - 1] > 0f && f0[i + 1] > 0f) {
                val hi = max(f0[i - 1], f0[i + 1])
                if (abs(f0[i - 1] - f0[i + 1]) / hi < 0.25f) {
                    f0[i] = 0.5f * (f0[i - 1] + f0[i + 1])
                }
            }
        }

        // Mediana 5 puntos dentro de cada isla + descartar islas < 25 ms (5 tramas)
        var i = 0
        while (i < nFrames) {
            if (f0[i] > 0f) {
                var j = i
                while (j < nFrames && f0[j] > 0f) j++
                val len = j - i
                if (len < 5) {
                    for (k in i until j) f0[k] = 0f
                } else {
                    val sm = median5(f0, i, j)
                    for (k in 0 until len) f0[i + k] = sm[k]
                }
                i = j
            } else {
                i++
            }
        }
        return YinTrack(f0, hop, win)
    }

    private fun median5(arr: FloatArray, from: Int, toExclusive: Int): FloatArray {
        val len = toExclusive - from
        val out = FloatArray(len)
        val tmp = FloatArray(5)
        for (i in 0 until len) {
            val lo = max(from, from + i - 2)
            val hi = min(toExclusive, from + i + 3)
            var c = 0
            for (k in lo until hi) tmp[c++] = arr[k]
            tmp.sort(0, c)
            out[i] = tmp[c / 2]
        }
        return out
    }

    private fun findPitchMarks(
        xLp: FloatArray,
        islandStart: Int,
        islandEnd: Int,
        f0Frames: FloatArray,
        hop: Int,
        win: Int,
        sr: Int
    ): IntArray {
        if (islandEnd - islandStart < 16) return IntArray(0)
        var maxPos = Float.NEGATIVE_INFINITY
        var maxNeg = Float.NEGATIVE_INFINITY
        for (k in islandStart until islandEnd) {
            val v = xLp[k]
            if (v > maxPos) maxPos = v
            if (-v > maxNeg) maxNeg = -v
        }
        val sign = if (maxPos >= maxNeg) 1f else -1f

        val minP = max(1, (sr / 360f).toInt())
        val maxP = (sr / 75f).toInt()
        fun localT0(pos: Int): Int {
            val fi = ((pos - win * 0.5f) / hop).roundToInt().coerceIn(0, f0Frames.lastIndex)
            var f = f0Frames[fi]
            if (f <= 0f) {
                for (d in 1..5) {
                    if (fi - d >= 0 && f0Frames[fi - d] > 0f) { f = f0Frames[fi - d]; break }
                    if (fi + d < f0Frames.size && f0Frames[fi + d] > 0f) { f = f0Frames[fi + d]; break }
                }
            }
            if (f <= 0f) f = 190f
            return (sr / f).roundToInt().coerceIn(minP, maxP)
        }

        val marks = ArrayList<Int>((islandEnd - islandStart) / max(1, minP))
        var t0 = localT0(islandStart)
        val firstEnd = min(islandEnd, islandStart + (1.2f * t0).toInt())
        var cur = islandStart
        var bestVal = Float.NEGATIVE_INFINITY
        for (k in islandStart until max(islandStart + 1, firstEnd)) {
            val v = xLp[k] * sign
            if (v > bestVal) { bestVal = v; cur = k }
        }
        marks.add(cur)

        while (true) {
            t0 = localT0(cur)
            val lo = cur + (0.72f * t0).roundToInt()
            val hi = min(islandEnd, cur + (1.32f * t0).roundToInt())
            if (lo >= islandEnd || hi <= lo) break
            var nxt = lo
            var bv = Float.NEGATIVE_INFINITY
            for (k in lo until hi) {
                val v = xLp[k] * sign
                if (v > bv) { bv = v; nxt = k }
            }
            if (nxt <= cur) break
            marks.add(nxt)
            cur = nxt
        }
        return marks.toIntArray()
    }

    private fun nearestMarkIndex(marks: IntArray, target: Double): Int {
        var lo = 0
        var hi = marks.lastIndex
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (marks[mid] < target) lo = mid + 1 else hi = mid
        }
        return if (lo > 0 && abs(marks[lo] - target) > abs(target - marks[lo - 1])) lo - 1 else lo
    }

    private fun rmsSpeech(x: FloatArray, from: Int, toExclusive: Int): Float {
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

    private fun lowPassCoefficients(freqHz: Double, sr: Int): DoubleArray {
        val w = 2.0 * PI * freqHz / sr
        val al = sin(w) / (2.0 * 0.707)
        val a0 = 1.0 + al
        return doubleArrayOf(
            (1.0 - cos(w)) / 2.0 / a0,
            (1.0 - cos(w)) / a0,
            (1.0 - cos(w)) / 2.0 / a0,
            -2.0 * cos(w) / a0,
            (1.0 - al) / a0
        )
    }

    private fun zeroPhaseBiquad(x: FloatArray, k: DoubleArray): FloatArray {
        val fwd = FloatArray(x.size)
        var x1 = 0.0; var x2 = 0.0; var y1 = 0.0; var y2 = 0.0
        for (i in x.indices) {
            val v = k[0] * x[i] + k[1] * x1 + k[2] * x2 - k[3] * y1 - k[4] * y2
            x2 = x1; x1 = x[i].toDouble(); y2 = y1; y1 = v
            fwd[i] = v.toFloat()
        }
        val bwd = FloatArray(x.size)
        x1 = 0.0; x2 = 0.0; y1 = 0.0; y2 = 0.0
        for (i in x.lastIndex downTo 0) {
            val v = k[0] * fwd[i] + k[1] * x1 + k[2] * x2 - k[3] * y1 - k[4] * y2
            x2 = x1; x1 = fwd[i].toDouble(); y2 = y1; y1 = v
            bwd[i] = v.toFloat()
        }
        return bwd
    }
}
