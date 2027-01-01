package com.vozcine.tts.engine

/** Convierte fonemas en la secuencia que espera la voz: inicio, fonema, relleno, …, fin. */
object PiperInput {
    fun encode(phonemes: String, ids: Map<Char, LongArray>): LongArray? {
        val start = ids['^'] ?: return null
        val pad = ids['_'] ?: return null
        val end = ids['$'] ?: return null
        val out = ArrayList<Long>(phonemes.length * 2 + 4)
        fun add(a: LongArray) { for (v in a) out.add(v) }
        add(start); add(pad)
        var letters = 0
        for (c in phonemes) {
            if (c == 'ˌ') continue
            val id = ids[c] ?: continue
            add(id); add(pad)
            if (c.isLetter()) letters++
        }
        if (letters == 0) return null
        add(end)
        return out.toLongArray()
    }
}
