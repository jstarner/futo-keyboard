package org.futo.voiceinput.shared.sherpa

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import kotlinx.coroutines.DelicateCoroutinesApi
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.newSingleThreadContext
import kotlinx.coroutines.withContext
import org.futo.voiceinput.shared.ggml.InferenceCancelledException
import org.futo.voiceinput.shared.ggml.InvalidModelException
import org.futo.voiceinput.shared.types.VoiceInputModel
import java.io.File
import java.io.IOException
import java.util.zip.ZipFile

private const val TAG = "SherpaModel"

private const val SAMPLE_RATE = 16000
private const val NUM_THREADS = 4

// Peel Listen skips words past 30 seconds, so longer audio is cut at its quietest moment
// between 15 and 25 seconds, as peel_listen.py does
private const val SHORTEST_PIECE = 15 * SAMPLE_RATE
private const val LONGEST_PIECE = 25 * SAMPLE_RATE

// The model needs at least one second
private const val MIN_PIECE = SAMPLE_RATE

private const val EXTRACTED_DIR = "sherpa-models"
private const val COMPLETE_MARKER = ".complete"

private val HOTWORD_CHARS = Regex("[^a-z' ]")
private val WHITESPACE = Regex("\\s+")

@OptIn(DelicateCoroutinesApi::class)
private val sherpaContext = newSingleThreadContext("sherpa-inference")

/**
 * A sherpa-onnx transducer model in a zip: encoder*.onnx, decoder*.onnx, joiner*.onnx and
 * tokens.txt, plus optional bpe.vocab (needed for hotwords) and low-memory.cfg (onnxruntime
 * session options). Files may be in a folder inside the zip.
 */
object SherpaModelFiles {
    private val REQUIRED = listOf("encoder", "decoder", "joiner")

    private fun kindOf(name: String): String? {
        val base = name.substringAfterLast('/')
        return when {
            base == "tokens.txt" || base == "bpe.vocab" || base == "low-memory.cfg" -> base
            base.endsWith(".onnx") -> REQUIRED.firstOrNull { base.startsWith(it) }
            else -> null
        }
    }

    /** True if the zip's entry names make a sherpa-onnx transducer model */
    fun isModel(entryNames: Collection<String>): Boolean {
        val kinds = entryNames.mapNotNull { kindOf(it) }.toSet()
        return kinds.containsAll(REQUIRED) && "tokens.txt" in kinds
    }

    /** Unpacks [zip] once into the app's no-backup folder, and returns that folder */
    @Throws(IOException::class)
    fun extract(context: Context, zip: File): File {
        val parent = File(context.noBackupFilesDir, EXTRACTED_DIR)
        val dir = File(parent, "${zip.name}-${zip.length()}-${zip.lastModified()}")
        if(File(dir, COMPLETE_MARKER).exists()) return dir

        // Older copies of the same model file
        parent.listFiles { f -> f.name.startsWith("${zip.name}-") }?.forEach { it.deleteRecursively() }

        val tmp = File(parent, dir.name + ".tmp")
        tmp.deleteRecursively()
        tmp.mkdirs()
        ZipFile(zip).use { z ->
            for(entry in z.entries()) {
                if(entry.isDirectory) continue
                val kind = kindOf(entry.name) ?: continue
                // Saved under a fixed name, so entry paths can't point outside the folder
                val out = File(tmp, if(kind in REQUIRED) "$kind.onnx" else kind)
                z.getInputStream(entry).use { input -> out.outputStream().use { input.copyTo(it, 1 shl 16) } }
            }
        }
        if(!isModel(tmp.list()!!.toList())) {
            tmp.deleteRecursively()
            throw IOException("The zip is not a sherpa-onnx transducer model")
        }
        File(tmp, COMPLETE_MARKER).createNewFile()
        if(!tmp.renameTo(dir)) throw IOException("Could not move the extracted model into place")
        return dir
    }
}

/**
 * English transducer model on sherpa-onnx, such as Peel Listen 1. Formatting marks in the
 * output become capitals and punctuation, and spoken numbers become digits. The glossary
 * is used as hotwords. The language and symbol suppression options are ignored.
 */
class SherpaModel(
    context: Context,
    zip: File
) : VoiceInputModel {
    private var recognizer: OfflineRecognizer? = null
    private val hasBpeVocab: Boolean
    @Volatile private var cancelled = false

    init {
        val start = SystemClock.elapsedRealtime()
        try {
            val dir = SherpaModelFiles.extract(context, zip)
            fun path(name: String) = File(dir, name).absolutePath
            hasBpeVocab = File(dir, "bpe.vocab").exists()
            val sessionOptions = File(dir, "low-memory.cfg")

            recognizer = OfflineRecognizer(
                config = OfflineRecognizerConfig(
                    featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
                    modelConfig = OfflineModelConfig(
                        transducer = OfflineTransducerModelConfig(
                            encoder = path("encoder.onnx"),
                            decoder = path("decoder.onnx"),
                            joiner = path("joiner.onnx"),
                        ),
                        tokens = path("tokens.txt"),
                        numThreads = NUM_THREADS,
                        modelType = "transducer",
                        modelingUnit = if(hasBpeVocab) "bpe" else "",
                        bpeVocab = if(hasBpeVocab) path("bpe.vocab") else "",
                        provider = if(sessionOptions.exists()) "cpu:${sessionOptions.absolutePath}" else "cpu",
                    ),
                    decodingMethod = "modified_beam_search",
                    maxActivePaths = 4,
                    hotwordsScore = 1.0f,
                )
            )
        } catch(e: IOException) {
            Log.e(TAG, "Failed to unpack model", e)
            throw InvalidModelException(e.message ?: "The model could not be unpacked")
        } catch(e: IllegalArgumentException) {
            Log.e(TAG, "Failed to load model", e)
            throw InvalidModelException(e.message ?: "The model could not be loaded")
        } catch(e: LinkageError) {
            // libsherpa-onnx-jni.so is only shipped for arm64-v8a
            Log.e(TAG, "Failed to load native library", e)
            throw InvalidModelException("This device is not supported")
        }
        Log.i(TAG, "Loaded model in ${SystemClock.elapsedRealtime() - start} ms")
    }

    // Lowercase words joined with "/", as peel_listen.py writes them
    private fun hotwords(glossary: List<String>): List<String> {
        if(!hasBpeVocab) return emptyList()
        return glossary.map { it.lowercase().replace(HOTWORD_CHARS, " ").trim().split(WHITESPACE).joinToString(" ") }
            .filter { it.isNotEmpty() }
            .distinct()
    }

    private fun pieces(samples: FloatArray): List<IntRange> {
        val out = mutableListOf<IntRange>()
        var start = 0
        while(samples.size - start > LONGEST_PIECE) {
            val step = SAMPLE_RATE / 5
            val from = start + SHORTEST_PIECE
            val to = start + LONGEST_PIECE
            var best = 0
            var bestLoudness = Double.MAX_VALUE
            var offset = 0
            while(offset < (to - from) - step) {
                var sum = 0.0
                for(i in from + offset until from + offset + step) sum += samples[i] * samples[i]
                if(sum < bestLoudness) {
                    bestLoudness = sum
                    best = offset
                }
                offset += step / 2
            }
            val cut = from + best + step / 2
            out.add(start until cut)
            start = cut
        }
        if(start < samples.size) out.add(start until samples.size)
        return out
    }

    @Throws(InferenceCancelledException::class)
    override suspend fun infer(
        samples: FloatArray,
        glossary: List<String>,
        languages: Array<String>,
        bailLanguages: Array<String>,
        suppressNonSpeechTokens: Boolean,
        partialResultCallback: (String) -> Unit
    ): String = withContext(sherpaContext) {
        val model = recognizer ?: throw IllegalStateException("SherpaModel has already been closed, cannot infer")
        // AudioRecognizer cancels the job before calling cancel(), so a cancel that comes
        // before this reset still stops here
        cancelled = false
        ensureActive()

        val words = hotwords(glossary)
        val hotwordString = words.joinToString("/")

        val start = SystemClock.elapsedRealtime()
        val pieces = pieces(samples)
        val texts = mutableListOf<String>()
        for(piece in pieces) {
            // sherpa-onnx can't stop a decode once it starts
            if(cancelled) throw InferenceCancelledException()

            val audio = samples.copyOfRange(piece.first, piece.last + 1).let {
                if(it.size < MIN_PIECE) it.copyOf(MIN_PIECE) else it
            }
            val stream = if(hotwordString.isNotEmpty()) model.createStream(hotwordString) else model.createStream()
            val text = try {
                stream.acceptWaveform(audio, SAMPLE_RATE)
                model.decode(stream)
                model.getResult(stream).text
            } finally {
                stream.release()
            }

            applyMarks(text).let { if(it.isNotEmpty()) texts.add(it) }
            if(pieces.size > 1) partialResultCallback(spokenNumbersToDigits(texts.joinToString(" "), words))
        }
        if(cancelled) throw InferenceCancelledException()

        val elapsed = SystemClock.elapsedRealtime() - start
        Log.i(TAG, "Transcribed ${samples.size * 1000L / SAMPLE_RATE} ms of audio in $elapsed ms (${words.size} hotwords)")

        return@withContext spokenNumbersToDigits(texts.joinToString(" "), words)
    }

    override fun cancel() {
        cancelled = true
    }

    override suspend fun close() = withContext(sherpaContext) {
        recognizer?.release()
        recognizer = null
    }
}
