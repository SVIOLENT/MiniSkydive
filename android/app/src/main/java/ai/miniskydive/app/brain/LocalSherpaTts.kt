package ai.miniskydive.app.brain

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.util.Log
import com.k2fsa.sherpa.onnx.GeneratedAudio
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/**
 * Fully offline TTS backed by the bundled sherpa-onnx JNI + MeloTTS zh_en model.
 * Free, no API key, no network. Falls back to system TTS in FloatingCompanionService on error.
 */
class LocalSherpaTts(private val context: Context) {

    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "miniskydive-local-tts").apply { isDaemon = true }
    }
    private val generation = AtomicInteger(0)

    @Volatile
    private var tts: OfflineTts? = null

    @Volatile
    private var activeTrack: AudioTrack? = null

    @Volatile
    private var active = false

    val isSpeaking: Boolean
        get() = active

    fun speak(
        text: String,
        onStart: () -> Unit,
        onDone: () -> Unit,
        onError: () -> Unit,
    ) {
        val myGeneration = generation.incrementAndGet()
        worker.execute {
            try {
                val engine = ensureEngine() ?: throw IllegalStateException("local TTS init failed")
                if (myGeneration != generation.get()) {
                    onDone()
                    return@execute
                }
                val audio = engine.generate(text, 0, 1.0f)
                if (audio.samples.isEmpty() || myGeneration != generation.get()) {
                    onDone()
                    return@execute
                }
                playAudio(audio, myGeneration, onStart, onDone)
            } catch (t: Throwable) {
                Log.w(TAG, "local TTS failed: ${t.message}")
                if (myGeneration == generation.get()) onError() else onDone()
            }
        }
    }

    private fun ensureEngine(): OfflineTts? {
        tts?.let { return it }
        synchronized(this) {
            tts?.let { return it }
            val base = "models/vits-melo-tts-zh_en"
            val vits = OfflineTtsVitsModelConfig().apply {
                model = "$base/model.onnx"
                lexicon = "$base/lexicon.txt"
                tokens = "$base/tokens.txt"
            }
            val modelConfig = OfflineTtsModelConfig().apply {
                this.vits = vits
                numThreads = 2
                provider = "cpu"
                debug = false
            }
            val config = OfflineTtsConfig().apply {
                model = modelConfig
                ruleFsts = "$base/phone.fst,$base/date.fst,$base/number.fst"
                maxNumSentences = 1
                silenceScale = 0.2f
            }
            val engine = OfflineTts(assetManager = context.assets, config = config)
            tts = engine
            return engine
        }
    }

    private fun playAudio(
        audio: GeneratedAudio,
        myGeneration: Int,
        onStart: () -> Unit,
        onDone: () -> Unit,
    ) {
        val sampleRate = audio.sampleRate
        val minBuffer = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_FLOAT,
        )
        if (minBuffer <= 0) throw IllegalStateException("AudioTrack buffer error: $minBuffer")

        val attributes = AudioAttributes.Builder()
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .setUsage(AudioAttributes.USAGE_MEDIA)
            .build()
        val format = AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
            .setSampleRate(sampleRate)
            .build()
        val track = AudioTrack(
            attributes,
            format,
            maxOf(minBuffer, 8192),
            AudioTrack.MODE_STREAM,
            AudioManager.AUDIO_SESSION_ID_GENERATE,
        )
        if (myGeneration != generation.get()) {
            try {
                track.release()
            } catch (_: Throwable) {
            }
            onDone()
            return
        }

        activeTrack = track
        active = true
        onStart()
        try {
            track.play()
            val samples = audio.samples
            var offset = 0
            while (offset < samples.size && myGeneration == generation.get()) {
                val count = minOf(4096, samples.size - offset)
                val written = track.write(samples, offset, count, AudioTrack.WRITE_BLOCKING)
                if (written <= 0) break
                offset += written
            }
        } catch (t: Throwable) {
            Log.w(TAG, "playback failed: ${t.message}")
        } finally {
            active = false
            if (activeTrack === track) activeTrack = null
            try {
                track.stop()
            } catch (_: Throwable) {
            }
            try {
                track.release()
            } catch (_: Throwable) {
            }
            onDone()
        }
    }

    fun stop() {
        generation.incrementAndGet()
        active = false
        val track = activeTrack
        activeTrack = null
        if (track != null) {
            try {
                track.pause()
                track.flush()
                track.stop()
            } catch (_: Throwable) {
            }
        }
    }

    fun shutdown() {
        stop()
        try {
            worker.execute {
                try {
                    tts?.release()
                } catch (_: Throwable) {
                }
                tts = null
            }
        } catch (_: Throwable) {
        }
        worker.shutdown()
    }

    companion object {
        private const val TAG = "MiniSkydiveLocalTts"
    }
}
