package io.github.ngh3651.rummikubcoach

import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The real Python coach inside the app (Chaquopy): starts, takes a frame the way CoachService
 * hands it over (a Kotlin ByteArray), and answers with JSON the overlay can read.
 */
@RunWith(AndroidJUnit4::class)
class PythonBridgeTest {

    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    /** A flat frame in the colour of the game's background (no table, no tiles). */
    private fun darkFrame(w: Int = 1170, h: Int = 540): RgbFrame {
        val rgb = ByteArray(w * h * 3)
        for (i in 0 until w * h) {
            rgb[3 * i] = 15
            rgb[3 * i + 1] = 45
            rgb[3 * i + 2] = 100
        }
        return RgbFrame(rgb, w, h)
    }

    @Test
    fun coachStartsAndReadsAFrame() {
        val t0 = SystemClock.elapsedRealtime()
        PythonCoach.ensurePython(context)
        val t1 = SystemClock.elapsedRealtime()
        val coach = PythonCoach(context)
        coach.start(CoachSettings(players = 2, turnSeconds = 60, melded = false, debug = true))
        val t2 = SystemClock.elapsedRealtime()
        try {
            val frame = darkFrame()
            val json = coach.feed(frame, SystemClock.elapsedRealtime() / 1000.0)
            val t3 = SystemClock.elapsedRealtime()
            val again = coach.feed(frame, SystemClock.elapsedRealtime() / 1000.0)
            val t4 = SystemClock.elapsedRealtime()

            val o = JSONObject(json)
            assertEquals(1, o.getInt("v"))
            val f = CoachFrame.parse(json)
            assertNotEquals("coach error: ${f.warn}", CoachFrame.ERROR, f.state)
            assertEquals(CoachFrame.WAITING, f.state)
            assertTrue("status is shown in the chip", f.status.isNotEmpty())
            assertEquals(null, f.step)
            assertEquals(CoachFrame.WAITING, CoachFrame.parse(again).state)

            val report = "python start: ${t1 - t0} ms\n" +
                "PhoneCoach(2, 60.0, False, True): ${t2 - t1} ms\n" +
                "first feed 1170x540: ${t3 - t2} ms (python says ${f.ms} ms)\n" +
                "second feed: ${t4 - t3} ms\n" +
                "answer: $json\n"
            Log.i(TestOutput.TAG, report)
            TestOutput.text("python-timing.txt", report)
            assertTrue("a frame should take seconds at most, took ${t4 - t3} ms", t4 - t3 < 20_000)
        } finally {
            coach.close()
        }
    }

    @Test
    fun aBrokenFrameIsAnErrorStateNotACrash() {
        PythonCoach.ensurePython(context)
        val coach = PythonCoach(context)
        coach.start(CoachSettings())
        try {
            // three bytes short: Python must answer "error" instead of throwing across the bridge
            val bad = RgbFrame(ByteArray(100 * 50 * 3 - 3), 100, 50)
            val f = CoachFrame.parse(coach.feed(bad, 1.0))
            assertEquals(CoachFrame.ERROR, f.state)
            // and the next good frame is processed normally
            assertNotEquals(CoachFrame.ERROR, CoachFrame.parse(coach.feed(darkFrame(), 2.0)).state)
            coach.setMelded(true)
            coach.setDebug(false)
        } finally {
            coach.close()
        }
    }
}
