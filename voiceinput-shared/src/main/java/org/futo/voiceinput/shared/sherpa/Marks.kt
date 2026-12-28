package org.futo.voiceinput.shared.sherpa

// Port of _tidy from peel_listen.py in BananaPeelLabs/peel-listen-1 (Apache-2.0)

private val MARK = Regex("(<[^<> ]+>)")
private val WHITESPACE = Regex("\\s+")
private val FIRST_LOWERCASE = Regex("[a-z]")

private fun capitalize(word: String): String {
    val first = FIRST_LOWERCASE.find(word) ?: return word
    return word.replaceRange(first.range, first.value.uppercase())
}

/** Peel Listen writes formatting as tokens: "hey <cap> peel <cap> <,>" becomes "Hey Peel," */
fun applyMarks(text: String): String {
    val out = mutableListOf<String>()
    for(w in text.replace(MARK, " $1 ").split(WHITESPACE)) {
        if(w.isEmpty()) continue
        when {
            w == "<cap>" && out.isNotEmpty() -> out[out.size - 1] = capitalize(out.last())
            w == "<upp>" && out.isNotEmpty() -> out[out.size - 1] = out.last().uppercase()
            w == "<.>" || w == "<,>" || w == "<?>" -> if(out.isNotEmpty()) out[out.size - 1] = out.last() + w[1]
            w != "<unk>" && w != "<cap>" && w != "<upp>" -> out.add(w)
        }
    }
    return out.joinToString(" ")
}
