package org.futo.voiceinput.shared.sherpa

// Port of to_digits from peel_listen.py in BananaPeelLabs/peel-listen-1 (Apache-2.0).
// Keep it in step with that code: SpokenNumbersTest checks outputs it produced.

private val ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " +
        "seventeen eighteen nineteen").split(" ")
private val DIGIT_WORDS = ONES.take(10).toSet()
private val TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split(" ")
private val VALUE: Map<String, Int> = ONES.withIndex().associate { it.value to it.index } +
        TENS.withIndex().associate { it.value to 20 + 10 * it.index }
private val SCALE = mapOf("thousand" to 1_000L, "million" to 1_000_000L, "billion" to 1_000_000_000L)
private val PLACE: Map<String, Int> = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth " +
        "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth").split(" ")
    .withIndex().associate { it.value to it.index + 1 } +
        VALUE.filterKeys { it in TENS }.mapKeys { it.key.dropLast(1) + "ieth" }
private val DECADE: Map<String, Int> = VALUE.filterKeys { it in TENS }.mapKeys { it.key.dropLast(1) + "ies" }
private val MONTHS = "january february march april may june july august september october november december".split(" ").toSet()
private val UNITS = ("seconds minutes hours degrees miles kilometers meters feet inches pounds ounces " +
        "grams kilograms cups tablespoons teaspoons liters litres gallons quarts pints megabytes gigabytes minute " +
        "hour second cents degree percent dollars").split(" ").toSet()
private val CLOCK = setOf("am", "pm", "o'clock")
private val BEFORE_TIME = "at for to by until till from around about before after it's is".split(" ").toSet()
private val LABELS = "number chapter episode season page room channel level step volume route highway".split(" ").toSet()
private val MATH = "plus minus times divided multiplied".split(" ").toSet()
private val LINKS = "and or to by plus minus times over than".split(" ").toSet() + setOf("divided by", "multiplied by")
private val NAMES = setOf("pilots", "niners", "something", "somethings")  // Twenty One Pilots, Forty Niners, twenty something

private val WORD_AND_MARKS = Regex("(.*?)([.,?!]*)")
private val PLAIN_NUMBER = Regex("[\\d,]+")
private val WHITESPACE = Regex("\\s+")

private class Found(val text: String, val first: Int, val next: Int, var sure: Boolean?)

/**
 * Writes numbers the way people type them: "fifty three" becomes 53, and "seven thirty pm" becomes 7:30 pm.
 * Numbers under ten stay words unless a unit, a time, or another number beside them calls for digits.
 *
 * @param keep phrases to leave as they are, such as "Ocean's Eleven"
 */
fun spokenNumbersToDigits(text: String, keep: Collection<String> = emptyList()): String {
    val parts = text.split(WHITESPACE).filter { it.isNotEmpty() }.map {
        val m = WORD_AND_MARKS.matchEntire(it)!!
        m.groupValues[1] to m.groupValues[2]
    }
    val n = parts.size
    val w = (parts.map { it.first.lowercase() } + List(4) { "" }).toMutableList()
    // A number never runs on past a comma or a full stop
    val end = parts.map { it.second.isNotEmpty() } + List(4) { true }

    val kept = HashSet<Int>()
    for(phrase in keep) {
        val k = phrase.lowercase().split(' ').filter { it.isNotEmpty() }
        if(k.isEmpty()) continue
        for(i in 0 until n) {
            if(i + k.size <= w.size && w.subList(i, i + k.size) == k) {
                for(j in k.indices) kept.add(i + j)
            }
        }
    }

    fun word(j: Int) = if(j < w.size) w[j] else ""
    fun ended(j: Int) = if(j < 0) end.last() else if(j >= end.size) true else end[j]
    fun follows(j: Int) = if(ended(j - 1)) "" else word(j)

    fun small(i: Int): Pair<Long, Int>? {  // 0 to 99
        val v = VALUE[word(i)] ?: return null
        val next = VALUE[follows(i + 1)] ?: 0
        if(v >= 20 && next in 1..9) return (v + VALUE[w[i + 1]]!!).toLong() to i + 2
        return v.toLong() to i + 1
    }

    // The small number that continues one ending before j, with or without "and"
    fun after(j: Int): Pair<Long, Int>? {
        val a = j + (if(follows(j) == "and" && !ended(j)) 1 else 0)
        val more = if(ended(j - 1)) null else small(a)
        return if(more != null && more.first != 0L && follows(more.second) != "hundred") more else null
    }

    fun number(i: Int): Pair<Long, Int>? {
        var total = 0L
        var j = i
        var limit = 1_000_000_000_000L
        while(true) {
            var part = if(j == i || !ended(j - 1)) small(j) else null
            if(j > i && part == null && follows(j) == "and" && !ended(j)) {
                part = small(j + 1)
                if(part != null && follows(part.second) == "hundred") part = null
            }
            if(part == null) return if(j > i) total to j else null
            var (v, k) = part
            if(v != 0L && follows(k) == "hundred") {
                v *= 100
                k += 1
                val more = after(k)
                if(more != null) {
                    v += more.first
                    k = more.second
                }
            }
            val scale = SCALE[follows(k)] ?: 0L
            if(v != 0L && scale in 1 until limit) {
                total += v * scale
                j = k + 1
                limit = scale
                continue
            }
            return if(v < limit && (v != 0L || total == 0L)) (total + v) to k else total to j
        }
    }

    fun write(v: Long): String {
        for(name in listOf("billion", "million")) {
            val s = SCALE[name]!!
            if(v >= s && v % s == 0L) return "${v / s} $name"
        }
        return if(v >= 10000) "%,d".format(java.util.Locale.ROOT, v) else v.toString()
    }

    fun place(v: Int): String {
        val suffix = if(v % 100 in 11..13) "th" else when(v % 10) { 1 -> "st"; 2 -> "nd"; 3 -> "rd"; else -> "th" }
        return "$v$suffix"
    }

    fun twoDigits(v: Long) = v.toString().padStart(2, '0')
    fun words(from: Int, to: Int) = parts.subList(from, minOf(to, n)).joinToString(" ") { it.first }

    // (text, next word, sure) for whatever starts at word i. When not sure, it depends on the neighbors.
    fun find(i: Int): Triple<String, Int, Boolean?>? {
        val before = if(i == 0 || ended(i - 1)) "" else w[i - 1]
        val dated = before in MONTHS ||
                (before == "the" && w[i] in PLACE && follows(i + 1) == "of" && word(i + 2) in MONTHS)
        if(w[i] in PLACE && (dated || PLACE[w[i]]!! >= 10)) {
            return Triple(place(PLACE[w[i]]!!), i + 1, true)
        }
        if(w[i] in TENS && (PLACE[follows(i + 1)] ?: 0) in 1..9) {
            if(w[i + 1] != "second" || before in MONTHS || (before == "the" && (ended(i + 1) || word(i + 2) == "of"))) {
                return Triple(place(VALUE[w[i]]!! + PLACE[w[i + 1]]!!), i + 2, true)
            }
        }

        var run = i
        while(word(run) in DIGIT_WORDS || (run > i && word(run) == "oh")) {
            run += 1
            if(ended(run - 1)) break
        }
        val said = w.subList(i, run).map { if(it == "oh") 0 else VALUE[it]!! }
        // "divided by four thirty" is not a time
        val sums = before in MATH || (before == "by" && i > 1 && w[i - 2] in MATH)
        if(said.size > 2 && (said == listOf(9, 1, 1) || follows(run) in UNITS ||
                    (said.size > 3 && said != (said[0] until said[0] + said.size).toList()))) {
            return Triple(said.joinToString(""), run, true)
        }

        val few = w[i] == "a" && (follows(i + 1) == "hundred" || follows(i + 1) in SCALE)
        if(few) w[i] = "one"
        val got = number(i)
        if(few) w[i] = "a"
        if(got == null) return null

        var (v, j) = got
        var nxt = follows(j)
        var two = if(ended(j - 1)) null else small(j)
        if(word(j) == "oh" && !ended(j - 1) && !ended(j) && (VALUE[word(j + 1)] ?: 0) in 1..9) {
            two = VALUE[w[j + 1]]!!.toLong() to j + 2
        }
        if(v in 17..20 && j == i + 1 && nxt in DECADE) return Triple("$v${DECADE[nxt]}s", j + 1, true)
        if(v in 11..20 && nxt == "hundreds") return Triple("${v}00s", j + 1, true)
        if(two != null && j == i + 1 && (two.first >= 10 || word(j) == "oh") && follows(two.second) !in VALUE) {
            val clock = follows(two.second) in CLOCK
            val measured = follows(two.second) in UNITS
            if(v in 1..12 && two.first < 60 && (clock || (before in BEFORE_TIME && !(measured || sums)))) {
                return Triple("$v:${twoDigits(two.first)}", two.second, true)
            }
            if(v in 1..9 && (measured || sums || follows(two.second) in MATH)) {  // "one seventy eight meters" is 178
                v = v * 100 + two.first
                j = two.second
                two = null
                nxt = follows(j)
            } else if(v in 17..20 && !measured) {
                return Triple("$v${twoDigits(two.first)}", two.second, true)
            }
        }
        if(two != null || nxt in NAMES) {  // "three fifty" could mean many things, so leave the words
            var t = two
            while(t != null) {
                j = t.second
                t = if(ended(j - 1)) null else small(j)
            }
            return Triple(words(i, j), j, null)
        }

        var out = write(v)
        var sure = v >= 10 || before in LABELS || nxt in CLOCK || (nxt in UNITS && v != 1L)
        if((nxt == "point" || nxt == "dot") && !ended(j)) {
            var k = j + 1
            var tail = ""
            while(word(k) in DIGIT_WORDS || word(k) == "oh") {
                tail += if(w[k] == "oh") "0" else VALUE[w[k]].toString()
                k += 1
                if(ended(k - 1)) break
            }
            if(tail.isEmpty()) {
                small(k)?.let { tail = it.first.toString(); k = it.second }
            }
            if(tail.isNotEmpty()) {
                out = "$out.$tail"
                j = k
                sure = true
                if(follows(j) in SCALE) {
                    out = "$out ${w[j]}"
                    j += 1
                }
            }
        }
        if(follows(j) == "percent") return Triple("$out%", j + 1, true)
        if(follows(j) == "dollars" || follows(j) == "dollar") {
            j += 1
            val more = after(j)
            if(more != null && (follows(more.second) == "cents" || follows(more.second) == "cent") && PLAIN_NUMBER.matches(out)) {
                return Triple("$$out.${twoDigits(more.first)}", more.second + 1, true)
            }
            return Triple("$$out", j, true)
        }
        if(few && j == i + 2) return Triple("${parts[i].first} ${parts[i + 1].first}", j, null)
        return Triple(out, j, sure)
    }

    val found = mutableListOf<Found>()
    var i = 0
    while(i < n) {
        val got = if(i in kept) null else find(i)
        found.add(if(got != null) Found(got.first, i, got.second, got.third) else Found(parts[i].first, i, i + 1, null))
        i = found.last().next
    }

    // "five or fifteen" should not become "five or 15"
    val numbers = found.filter { it.sure != null }
    for(order in listOf(numbers, numbers.reversed())) {
        for(idx in 0 until order.size - 1) {
            val a = order[idx]
            val b = order[idx + 1]
            val (first, last) = if(a.first <= b.first) a to b else b to a
            val between = w.subList(first.next, maxOf(first.next, last.first))
            val linked = between.joinToString(" ") in LINKS ||
                    (between.isNotEmpty() && between[0] in UNITS && (between.size == 1 || between.drop(1) == listOf("and")))
            val crossesEnd = (first.next - 1 until last.first).any { ended(it) }
            if(a.sure == true && b.sure == false && linked && !crossesEnd) b.sure = true
        }
    }

    return found.joinToString(" ") { f ->
        (if(f.sure == false) words(f.first, f.next) else f.text) + parts[f.next - 1].second
    }
}
