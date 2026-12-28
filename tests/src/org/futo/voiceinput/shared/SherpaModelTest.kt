package org.futo.voiceinput.shared

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.futo.voiceinput.shared.sherpa.SherpaModel
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

private const val TAG = "SherpaModelTest"

/**
 * Needs a zipped sherpa-onnx model (*.zip) and 16 kHz mono 16-bit sample*.wav clips pushed to
 * /sdcard/Android/data/<app id>/files/, and is skipped without them. With vocabulary.txt
 * (one term per line), each clip is also transcribed with those terms as hotwords.
 */
@RunWith(AndroidJUnit4::class)
class SherpaModelTest {
    private fun readSamples(file: File): FloatArray {
        val bytes = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        var position = 12
        while(position + 8 <= bytes.capacity()) {
            val id = String(bytes.array(), position, 4, Charsets.US_ASCII)
            val size = bytes.getInt(position + 4)
            if(id == "data") return FloatArray(size / 2) { bytes.getShort(position + 8 + it * 2) / 32768.0f }
            position += 8 + size + (size and 1)
        }
        throw IllegalArgumentException("No data chunk in ${file.name}")
    }

    private fun logProcessMemory(label: String) {
        val status = File("/proc/self/status").readLines()
            .filter { it.startsWith("VmHWM") || it.startsWith("VmRSS") || it.startsWith("RssAnon") }
        Log.i(TAG, "$label: ${status.joinToString { it.replace(Regex("\\s+"), " ") }}")
    }

    @Test
    fun transcribesSamples() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = context.getExternalFilesDir(null)!!
        val zip = dir.listFiles { f -> f.name.endsWith(".zip") }.orEmpty().firstOrNull()
        val clips = dir.listFiles { f -> f.name.startsWith("sample") && f.name.endsWith(".wav") }.orEmpty().sortedBy { it.name }
        assumeTrue(zip != null && clips.isNotEmpty())

        val vocabulary = File(dir, "vocabulary.txt").takeIf { it.exists() }?.readLines()?.filter { it.isNotBlank() }.orEmpty()

        logProcessMemory("Before")
        val model = SherpaModel(context, zip!!)
        logProcessMemory("Loaded")
        for(clip in clips) {
            val samples = readSamples(clip)
            // The first run has a cold cache
            model.infer(samples, listOf(), arrayOf(), arrayOf(), false) { }
            val text = model.infer(samples, listOf(), arrayOf(), arrayOf(), false) { }
            Log.i(TAG, "${clip.name}: $text")
            assertTrue(text.isNotBlank())
            if(vocabulary.isNotEmpty()) {
                Log.i(TAG, "${clip.name} with hotwords: ${model.infer(samples, vocabulary, arrayOf(), arrayOf(), false) { }}")
            }
        }
        logProcessMemory("Finished")
        model.close()
    }
}
