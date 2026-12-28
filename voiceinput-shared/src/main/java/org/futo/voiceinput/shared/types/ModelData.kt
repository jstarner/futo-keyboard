package org.futo.voiceinput.shared.types

import android.content.Context
import androidx.annotation.StringRes
import org.futo.voiceinput.shared.bark.BarkModel
import org.futo.voiceinput.shared.ggml.WhisperGGML
import org.futo.voiceinput.shared.sherpa.SherpaModel
import org.futo.voiceinput.shared.transcribe.TranscribeModel
import org.futo.voiceinput.shared.whistle.WhistleModel
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel


// Taken from https://github.com/tensorflow/tflite-support/blob/483c45d002cbed57d219fae1676a4d62b28fba73/tensorflow_lite_support/java/src/java/org/tensorflow/lite/support/common/FileUtil.java#L158
/**
 * Loads a file from the asset folder through memory mapping.
 *
 * @param context Application context to access assets.
 * @param filePath Asset path of the file.
 * @return the loaded memory mapped file.
 * @throws IOException if an I/O error occurs when loading the file model.
 */
@Throws(IOException::class)
private fun loadMappedFile(context: Context, filePath: String): MappedByteBuffer {
    context.assets.openFd(filePath).use { fileDescriptor ->
        FileInputStream(fileDescriptor.fileDescriptor).use { inputStream ->
            val fileChannel = inputStream.channel
            val startOffset = fileDescriptor.startOffset
            val declaredLength = fileDescriptor.declaredLength
            return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
        }
    }
}

/** Picks the backend for a model file based on its magic */
private fun loadVoiceInputModel(context: Context, buffer: MappedByteBuffer): VoiceInputModel {
    if(ModelFormat.isBark(buffer)) return BarkModel(context, buffer)

    return when(ModelFormat.magicOf(buffer)) {
        ModelFormat.WHISTLE_CACT_MAGIC -> WhistleModel(buffer)
        else -> WhisperGGML(buffer)
    }
}

// Maybe add `val languages: Set<Language>`
interface ModelLoader {
    @get:StringRes
    val name: Int

    fun exists(context: Context): Boolean
    fun getRequiredDownloadList(context: Context): List<String>

    fun load(context: Context): VoiceInputModel

    fun key(context: Context): Any
}

internal class ModelBuiltInAsset(
    override val name: Int,
    val ggmlFile: String
) : ModelLoader {
    override fun exists(context: Context): Boolean {
        return true
    }

    override fun getRequiredDownloadList(context: Context): List<String> {
        return listOf()
    }

    override fun load(context: Context): VoiceInputModel {
        val file = loadMappedFile(context, ggmlFile)
        return loadVoiceInputModel(context, file)
    }

    override fun key(context: Context): Any {
        return "BuiltIn$ggmlFile"
    }
}

@Throws(IOException::class)
private fun tryOpenDownloadedModel(file: File): MappedByteBuffer {
    val fis = file.inputStream()
    val channel = fis.channel

    return channel.map(
        FileChannel.MapMode.READ_ONLY,
        0, channel.size()
    ).load()
}

/**
 * GGUF models go to transcribe.cpp, which maps the file itself, and zipped sherpa-onnx models to
 * sherpa-onnx. The rest are read through a mapped buffer
 */
@Throws(IOException::class)
private fun loadVoiceInputModel(context: Context, file: File): VoiceInputModel {
    return when(ModelFormat.magicOf(file)) {
        ModelFormat.GGUF_MAGIC -> TranscribeModel(file.absolutePath)
        ModelFormat.ZIP_MAGIC -> SherpaModel(context, file)
        else -> loadVoiceInputModel(context, tryOpenDownloadedModel(file))
    }
}

internal class ModelDownloadable(
    override val name: Int,
    val ggmlFile: String,
    val checksum: String
) : ModelLoader {
    override fun exists(context: Context): Boolean {
        return getRequiredDownloadList(context).isEmpty()
    }

    override fun getRequiredDownloadList(context: Context): List<String> {
        return listOf(ggmlFile).filter {
            !File(context.filesDir, it).exists()
        }
    }

    override fun load(context: Context): VoiceInputModel {
        return loadVoiceInputModel(context, File(context.filesDir, ggmlFile))
    }

    override fun key(context: Context): Any {
        return "Downloadable$ggmlFile$checksum"
    }
}

public class ModelFileFile(
    override val name: Int,
    val file: File,
) : ModelLoader {
    override fun exists(context: Context): Boolean {
        return file.exists()
    }

    override fun getRequiredDownloadList(context: Context): List<String> {
        return listOf()
    }

    override fun load(context: Context): VoiceInputModel {
        return loadVoiceInputModel(context, file)
    }

    override fun key(context: Context): Any {
        return "File${file.absolutePath}"
    }
}
