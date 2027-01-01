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

        val basePitch = plan.pitch
        val endPitch = plan.endPitchShift
        val focusPositions = plan.focusPositions
        val focusLift = plan.focusPitchLift
        val minTailF0 = plan.minTailF0Hz

        val tailLift = if (minTailF0 > 0f) {
            val estTail = estimateTailMinF0(raw, sampleRate, basePitch)
            if (estTail in 85f..minTailF0) {
                min(1.16f, (minTailF0 + 3f) / estTail)
            } else 1f
        } else 1f

        val (aStart, aEnd) = TakeScorer.estimateActiveBounds(raw, sampleRate)
        val span = max(1, aEnd - aStart)
        val contourLen = max(1, (0.30f * sampleRate).toInt())
        val contourStart = max(aStart, aEnd - contourLen)
        val hasTailMod = (abs(endPitch) >= 0.004f || tailLift > 1.004f) && aEnd > contourStart + sampleRate / 50
        val hasFocusMod = focusPositions.isNotEmpty() && focusLift >= 0.004f && span >= (0.25f * sampleRate).toInt()

        var x = if (abs(basePitch - 1f) < 0.003f && !hasTailMod && !hasFocusMod) {
            raw.copyOf()
        } else {
            stretchWithProsody(
                raw = raw,
                sampleRate = sampleRate,
                basePitch = basePitch,
                endPitchShift = endPitch,
                tailLift = tailLift,
                aStart = aStart,
                aEnd = aEnd,
                contourStart = contourStart,
                focusPositions = if (hasFocusMod) focusPositions else emptyList(),
                focusLift = focusLift
            )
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

        // Énfasis suave en palabras clave dentro de la frase
        applyFocusEmphasis(x, sampleRate, focusPositions, plan.focusBoostDb)

        // Dinámica con puerta: protege sílabas débiles/finales sin levantar colas silenciosas
        gatedDynamics(x, sampleRate)

        level(x, plan.gainDb, plan.targetDbfs)

        // Fundido exterior de 15 ms dentro del margen de 60 ms
        applyEdgeTaper(x, min(max(1, (0.015f * sampleRate).toInt()), x.size / 4))
        return x
    }

    private fun estimateTailMinF0(raw: FloatArray, sampleRate: Int, pitchMult: Float): Float {
        val (aStart, aEnd) = TakeScorer.estimateActiveBounds(raw, sampleRate)
        if (aEnd <= aStart + (0.06f * sampleRate).toInt()) return 0f
        val segStart = max(aStart, aEnd - (0.40f * sampleRate).toInt())
        val fl = max(64, (0.032f * sampleRate).toInt())
        val hop = max(32, (0.010f * sampleRate).toInt())
        val minLag = max(1, (sampleRate / 340f).toInt())
        val maxLag = min(fl - 1, (sampleRate / 75f).toInt())
        if (maxLag <= minLag) return 0f
        val spRms = rmsOfSpeech(raw, aStart, aEnd + 1)
        val thr = (spRms * 0.08f) * (spRms * 0.08f)

        val f0s = ArrayList<Float>()
        var i = segStart
        val limitEnd = max(segStart + 1, aEnd - fl)
        while (i < limitEnd && i + fl <= raw.size) {
            var eSum = 0.0
            var mean = 0.0
            for (k in 0 until fl) {
                val v = raw[i + k]
                eSum += v * v
                mean += v
            }
            if (eSum / fl >= thr) {
                mean /= fl
                var e0 = 0.0
                for (k in 0 until fl) {
                    val d = raw[i + k] - mean
                    e0 += d * d
                }
                if (e0 > 1e-10) {
                    var bestR = 0.0
                    var bestLag = minLag
                    for (lag in minLag until maxLag) {
                        var corr = 0.0
                        val lim = fl - lag
                        for (k in 0 until lim) {
                            corr += (raw[i + k] - mean) * (raw[i + k + lag] - mean)
                        }
                        val r = corr / e0
                        if (r > bestR) {
                            bestR = r
                            bestLag = lag
                        }
                    }
                    if (bestR > 0.35) {
                        f0s.add((sampleRate.toFloat() / bestLag) * pitchMult)
                    }
                }
            }
            i += hop
        }
        if (f0s.isEmpty()) return 0f
        val sm = TakeScorer.median3(f0s)
        var minVal = Float.POSITIVE_INFINITY
        for (v in sm) if (v < minVal) minVal = v
        return if (minVal.isFinite()) minVal else 0f
    }

    private fun stretchWithProsody(
        raw: FloatArray,
        sampleRate: Int,
        basePitch: Float,
        endPitchShift: Float,
        tailLift: Float,
        aStart: Int,
        aEnd: Int,
        contourStart: Int,
        focusPositions: List<Float>,
        focusLift: Float
    ): FloatArray {
        val invContourLen = 1.0 / max(1, aEnd - contourStart)
        val hasTail = (abs(endPitchShift) >= 0.004f || tailLift > 1.004f) && aEnd > contourStart + sampleRate / 50
        val span = max(1, aEnd - aStart)
        val halfFw = 0.140 * sampleRate
        val fCenters = DoubleArray(focusPositions.size) { aStart + span * focusPositions[it].toDouble() }

        val outBuf = FloatArray((raw.size / basePitch * 1.18f).toInt().coerceAtLeast(1))
        var outCount = 0
        var pos = 0.0
        val lastIdx = raw.lastIndex

        while (pos < raw.size - 1 && outCount < outBuf.size) {
            val k = pos.toInt()
            val t = (pos - k).toFloat()
            val a = raw[(k - 1).coerceIn(0, lastIdx)]
            val b = raw[k.coerceIn(0, lastIdx)]
            val c = raw[(k + 1).coerceIn(0, lastIdx)]
            val d = raw[(k + 2).coerceIn(0, lastIdx)]
            outBuf[outCount++] = b + 0.5f * t * (
                c - a + t * (2f * a - 5f * b + 4f * c - d + t * (3f * (b - c) + d - a))
                )

            var instPitch = basePitch.toDouble()
            if (fCenters.isNotEmpty()) {
                var fAdd = 0.0
                for (fc in fCenters) {
                    val dist = abs(pos - fc)
                    if (dist < halfFw) {
                        val bell = 0.5 * (1.0 + cos(PI * dist / halfFw))
                        if (bell > fAdd) fAdd = bell
                    }
                }
                instPitch *= (1.0 + focusLift * fAdd)
            }
            if (hasTail && pos >= contourStart) {
                val u = ((pos - contourStart) * invContourLen).coerceIn(0.0, 1.0)
                val shape = 0.5 * (1.0 - cos(PI * u))
                instPitch *= (1.0 + endPitchShift * shape) * (1.0 + (tailLift - 1.0) * shape)
            }
            pos += instPitch.coerceIn(0.80, 1.25)
        }
        return if (outCount == outBuf.size) outBuf else outBuf.copyOf(outCount)
    }

    private fun applyFocusEmphasis(x: FloatArray, sr: Int, focusPositions: List<Float>, boostDb: Float) {
        if (focusPositions.isEmpty() || boostDb <= 0.05f || x.size < sr / 10) return
        val (aStart, aEnd) = TakeScorer.estimateActiveBounds(x, sr)
        val span = aEnd - aStart
        if (span < (0.25f * sr).toInt()) return
        val halfW = (0.130f * sr).toInt().coerceAtLeast(1)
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

    /**
     * Dinámica con puerta suave (envolvente RMS + suavizado de ganancia de 25 ms):
     * - Por encima de 1,35× RMS: compresión suave 1,8:1
     * - En banda de sílabas débiles/átonas [0,10×..0,50× RMS]: apoyo suave hasta +2,1 dB sin rizado
     * - Por debajo de 0,030× RMS: expansor suave descendente (nunca levanta colas ni silencio)
     */
    private fun gatedDynamics(x: FloatArray, sr: Int) {
        val rms = rmsOfSpeech(x, 0, x.size)
        if (rms <= 1e-5f) return
        val thrHi = rms * 1.35f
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
                env > thrHi -> (thrHi / env).pow(0.44f)
                env in thrWeakLo..thrWeakHi -> {
                    val u = (env - thrWeakLo) / (thrWeakHi - thrWeakLo)
                    1f + 0.28f * sin(PI * u).toFloat()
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
