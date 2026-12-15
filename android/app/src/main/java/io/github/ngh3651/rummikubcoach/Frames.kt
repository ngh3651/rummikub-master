package io.github.ngh3651.rummikubcoach

import kotlin.math.max
import kotlin.math.roundToInt

/** A packed RGB frame (3 bytes per pixel, row-major) as the Python coach reads it. */
class RgbFrame(val rgb: ByteArray, val width: Int, val height: Int)

/** Turning captured RGBA pixels into the small RGB frame the coach reads (pure Kotlin, JVM-tested). */
object Frames {
    /** The coach was measured on 2340-, 1170- and 819-px-wide screens; about 1170 is fast and accurate. */
    const val TARGET_WIDTH = 1170

    /** Integer box-filter factor that brings [width] closest to [target] (at least 1). */
    fun factorFor(width: Int, target: Int = TARGET_WIDTH): Int =
        max(1, (width.toFloat() / target).roundToInt())

    /**
     * RGBA_8888 pixels (rows [rowStride] bytes apart, [pixelStride] bytes per pixel) -> packed RGB,
     * each output pixel the average of a [k] x [k] block (the same as an area / box resize).
     */
    fun rgbaToRgb(src: ByteArray, width: Int, height: Int, rowStride: Int, pixelStride: Int, k: Int): RgbFrame {
        require(k >= 1) { "k must be >= 1" }
        val ow = width / k
        val oh = height / k
        val out = ByteArray(ow * oh * 3)
        val area = k * k
        val half = area / 2
        var o = 0
        for (oy in 0 until oh) {
            val rowBase = oy * k * rowStride
            for (ox in 0 until ow) {
                val blockBase = rowBase + ox * k * pixelStride
                if (k == 1) {
                    out[o] = src[blockBase]
                    out[o + 1] = src[blockBase + 1]
                    out[o + 2] = src[blockBase + 2]
                } else {
                    var r = 0
                    var g = 0
                    var b = 0
                    for (dy in 0 until k) {
                        var p = blockBase + dy * rowStride
                        for (dx in 0 until k) {
                            r += src[p].toInt() and 0xFF
                            g += src[p + 1].toInt() and 0xFF
                            b += src[p + 2].toInt() and 0xFF
                            p += pixelStride
                        }
                    }
                    out[o] = ((r + half) / area).toByte()
                    out[o + 1] = ((g + half) / area).toByte()
                    out[o + 2] = ((b + half) / area).toByte()
                }
                o += 3
            }
        }
        return RgbFrame(out, ow, oh)
    }

    /**
     * Does the captured pixel at ([x], [y]) show our magenta probe? The overlay window is drawn at
     * 80 % opacity, so over the game's dark blue corner it comes out around (207, 9, 224).
     */
    fun isProbe(src: ByteArray, x: Int, y: Int, rowStride: Int, pixelStride: Int): Boolean {
        val p = y * rowStride + x * pixelStride
        if (p < 0 || p + 2 >= src.size) return false
        val r = src[p].toInt() and 0xFF
        val g = src[p + 1].toInt() and 0xFF
        val b = src[p + 2].toInt() and 0xFF
        return r >= 150 && b >= 150 && g <= 100 && r - g >= 90 && b - g >= 90
    }
}

/**
 * Finds out whether our own drawings end up in the capture.
 *
 * With "share one app" (Android 14 QPR2+) the capture holds only the game, so the overlay is
 * invisible to the coach. With "share entire screen" the arrows would be captured and break
 * the tile reading. The overlay draws a tiny magenta probe in its top-left corner for the first
 * frames; if the captured frames show it, the service switches to "blink" capture (hide the
 * overlay for a moment whenever it grabs a frame).
 */
class LeakDetector(private val framesToCheck: Int = 8, private val hitsNeeded: Int = 2) {
    private var checked = 0
    private var hits = 0

    /** null while still deciding, then true (overlay is captured) or false. */
    var leaking: Boolean? = null
        private set

    val deciding: Boolean get() = leaking == null

    /** Report one captured frame taken while the probe was on screen. */
    fun observe(probeSeen: Boolean): Boolean? {
        if (leaking != null) return leaking
        checked++
        if (probeSeen) hits++
        if (hits >= hitsNeeded) leaking = true
        else if (checked >= framesToCheck) leaking = false
        return leaking
    }

    fun reset() {
        checked = 0
        hits = 0
        leaking = null
    }
}
