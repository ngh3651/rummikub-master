package io.github.ngh3651.rummikubcoach

import android.graphics.Bitmap
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.services.storage.TestStorage
import java.io.File

/**
 * Files the instrumented tests leave for people to look at (CI uploads them as an artifact):
 *
 * * through TestStorage - the Android Gradle plugin pulls these into
 *   app/build/outputs/connected_android_test_additional_output/ after the run;
 * * and into the app's external files dir (Android/data/<package>/files/overlay), for adb pull.
 *
 * Only drawings of made-up game states are written: never a capture of the real game.
 */
object TestOutput {
    const val TAG = "RummikubCoachTest"

    fun png(name: String, bmp: Bitmap) = write("$name.png") { out -> bmp.compress(Bitmap.CompressFormat.PNG, 100, out) }

    fun text(name: String, s: String) = write(name) { out -> out.write(s.toByteArray()) }

    private fun write(name: String, body: (java.io.OutputStream) -> Unit) {
        try {
            TestStorage().openOutputFile("overlay/$name").use(body)
        } catch (t: Throwable) {
            Log.w(TAG, "TestStorage could not save $name", t)
        }
        try {
            val dir = InstrumentationRegistry.getInstrumentation().targetContext.getExternalFilesDir("overlay")
            if (dir != null) {
                dir.mkdirs()
                File(dir, name).outputStream().use(body)
            }
        } catch (t: Throwable) {
            Log.w(TAG, "could not save $name to the files dir", t)
        }
    }
}
