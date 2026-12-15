package io.github.ngh3651.rummikubcoach

import android.content.Context
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform

/** Settings the Python coach is created with. */
data class CoachSettings(
    val players: Int = 2,
    val turnSeconds: Int = 60,
    val melded: Boolean = false,
    val debug: Boolean = false,
)

/**
 * The repository's Python coach running on the phone (Chaquopy).
 *
 * Python is not thread-safe the way we use it: call everything from ONE thread
 * (CoachService keeps a single-thread executor for this).
 */
class PythonCoach(private val context: Context) {
    private var coach: PyObject? = null

    val ready: Boolean get() = coach != null

    /** Starts Python (seconds on the very first launch: Chaquopy unpacks its files) and the coach. */
    fun start(settings: CoachSettings) {
        ensurePython(context)
        close()
        val module = Python.getInstance().getModule("rummikub.coach.mobile")
        coach = module.callAttr(
            "PhoneCoach",
            settings.players,
            settings.turnSeconds.toDouble(),
            settings.melded,
            settings.debug,
        )
    }

    /** One frame in, the coach's JSON out (see CoachFrame). */
    fun feed(frame: RgbFrame, seconds: Double): String {
        val c = coach ?: throw IllegalStateException("coach not started")
        return c.callAttr("feed", frame.rgb, frame.width, frame.height, seconds).toString()
    }

    fun setMelded(on: Boolean) {
        coach?.callAttr("set_melded", on)
    }

    fun setDebug(on: Boolean) {
        coach?.callAttr("set_debug", on)
    }

    fun close() {
        try {
            coach?.close()
        } catch (_: Throwable) {
        }
        coach = null
    }

    companion object {
        private val lock = Any()

        /** Python.start() may run only once per process. */
        fun ensurePython(context: Context) {
            synchronized(lock) {
                if (!Python.isStarted()) Python.start(AndroidPlatform(context.applicationContext))
            }
        }
    }
}
