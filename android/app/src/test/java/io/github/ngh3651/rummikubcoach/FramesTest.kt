package io.github.ngh3651.rummikubcoach

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FramesTest {

    /** An RGBA_8888 buffer like ImageReader's: [pad] extra bytes at the end of each row. */
    private fun rgba(width: Int, height: Int, pad: Int, pixel: (Int, Int) -> IntArray): Pair<ByteArray, Int> {
        val rowStride = width * 4 + pad
        val b = ByteArray(rowStride * height) { 0x55 }       // padding is garbage on purpose
        for (y in 0 until height) for (x in 0 until width) {
            val p = pixel(x, y)
            val o = y * rowStride + x * 4
            b[o] = p[0].toByte()
            b[o + 1] = p[1].toByte()
            b[o + 2] = p[2].toByte()
            b[o + 3] = 255.toByte()
        }
        return b to rowStride
    }

    private fun ByteArray.u(i: Int) = this[i].toInt() and 0xFF

    @Test
    fun factorBringsWidthNearTarget() {
        assertEquals(2, Frames.factorFor(2340))
        assertEquals(1, Frames.factorFor(1170))
        assertEquals(1, Frames.factorFor(819))
        assertEquals(3, Frames.factorFor(3120))
        assertEquals(1, Frames.factorFor(10))
        assertEquals(1, Frames.factorFor(0))
    }

    @Test
    fun copyWithoutScalingSkipsRowPadding() {
        val (src, stride) = rgba(3, 2, pad = 8) { x, y -> intArrayOf(10 * x + y, 200 + x, 255 - y) }
        val f = Frames.rgbaToRgb(src, 3, 2, stride, 4, 1)
        assertEquals(3, f.width)
        assertEquals(2, f.height)
        val expected = ByteArray(3 * 2 * 3)
        var o = 0
        for (y in 0 until 2) for (x in 0 until 3) {
            expected[o++] = (10 * x + y).toByte()
            expected[o++] = (200 + x).toByte()
            expected[o++] = (255 - y).toByte()
        }
        assertArrayEquals(expected, f.rgb)
    }

    @Test
    fun boxAverageRoundsToNearest() {
        // 4x2 -> 2x1; left block values 0, 1, 2, 3 (avg 1.5 -> 2), right block all 250
        val (src, stride) = rgba(4, 2, pad = 4) { x, y ->
            if (x < 2) intArrayOf(x + 2 * y, 255, 0) else intArrayOf(250, 0, 128)
        }
        val f = Frames.rgbaToRgb(src, 4, 2, stride, 4, 2)
        assertEquals(2, f.width)
        assertEquals(1, f.height)
        assertEquals(2, f.rgb.u(0))
        assertEquals(255, f.rgb.u(1))
        assertEquals(0, f.rgb.u(2))
        assertEquals(250, f.rgb.u(3))
        assertEquals(0, f.rgb.u(4))
        assertEquals(128, f.rgb.u(5))
    }

    @Test
    fun oddSizesDropTheRemainder() {
        val (src, stride) = rgba(5, 3, pad = 0) { _, _ -> intArrayOf(1, 2, 3) }
        val f = Frames.rgbaToRgb(src, 5, 3, stride, 4, 2)
        assertEquals(2, f.width)
        assertEquals(1, f.height)
        assertEquals(2 * 1 * 3, f.rgb.size)
    }

    @Test
    fun fullSizeScreenShrinksToCoachSize() {
        val w = 2340
        val h = 1080
        val (src, stride) = rgba(w, h, pad = 64) { _, _ -> intArrayOf(15, 45, 100) }
        val f = Frames.rgbaToRgb(src, w, h, stride, 4, Frames.factorFor(w))
        assertEquals(1170, f.width)
        assertEquals(540, f.height)
        assertEquals(1170 * 540 * 3, f.rgb.size)
        assertEquals(15, f.rgb.u(0))
        assertEquals(45, f.rgb.u(1))
        assertEquals(100, f.rgb.u(f.rgb.size - 1))
    }

    @Test
    fun probeIsMagentaOverAnything() {
        fun probeOver(r: Int, g: Int, b: Int): Boolean {
            // the overlay window is drawn at 80 % opacity
            val pr = (0.8 * 255 + 0.2 * r).toInt()
            val pg = (0.2 * g).toInt()
            val pb = (0.8 * 255 + 0.2 * b).toInt()
            val (src, stride) = rgba(8, 8, pad = 0) { x, y -> if (x < 6 && y < 6) intArrayOf(pr, pg, pb) else intArrayOf(r, g, b) }
            return Frames.isProbe(src, 3, 3, stride, 4)
        }
        assertTrue(probeOver(15, 45, 100))                 // the game's dark blue corner
        assertTrue(probeOver(255, 255, 255))
        assertTrue(probeOver(0, 255, 0))
        assertTrue(probeOver(0, 0, 0))
    }

    @Test
    fun gameColoursAreNotTheProbe() {
        for (c in listOf(intArrayOf(15, 45, 100), intArrayOf(208, 204, 193), intArrayOf(185, 25, 27),
            intArrayOf(26, 74, 238), intArrayOf(255, 215, 0), intArrayOf(232, 135, 65), intArrayOf(120, 40, 160))) {
            val (src, stride) = rgba(4, 4, pad = 0) { _, _ -> c }
            assertFalse(c.joinToString(), Frames.isProbe(src, 1, 1, stride, 4))
        }
    }

    @Test
    fun probeOutsideTheBufferIsFalse() {
        val (src, stride) = rgba(2, 2, pad = 0) { _, _ -> intArrayOf(207, 9, 224) }
        assertFalse(Frames.isProbe(src, 5, 5, stride, 4))
        assertFalse(Frames.isProbe(src, -1, 0, stride, 4))
    }

    @Test
    fun leakNeedsTwoSightings() {
        val d = LeakDetector(framesToCheck = 8, hitsNeeded = 2)
        assertTrue(d.deciding)
        assertNull(d.observe(true))
        assertNull(d.observe(false))
        assertEquals(true, d.observe(true))
        assertFalse(d.deciding)
        assertEquals(true, d.observe(false))               // the verdict sticks
    }

    @Test
    fun noLeakAfterEnoughCleanFrames() {
        val d = LeakDetector(framesToCheck = 8, hitsNeeded = 2)
        repeat(7) { assertNull(d.observe(it == 3)) }       // one stray hit is not enough
        assertEquals(false, d.observe(false))
        d.reset()
        assertTrue(d.deciding)
        assertNull(d.leaking)
    }
}
