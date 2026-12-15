package io.github.ngh3651.rummikubcoach

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class GeometryTest {

    @Test
    fun sameAspectMapsOneToOne() {
        val m = FrameMapper(2340f, 1080f, 2340f / 1080f)
        assertEquals(0f, m.left, 0f)
        assertEquals(0f, m.top, 0f)
        assertEquals(1170f, m.x(0.5f), 1e-3f)
        assertEquals(540f, m.y(0.5f), 1e-3f)
        val r = m.rect(FBox(0.1f, 0.2f, 0.3f, 0.4f))
        assertEquals(234f, r.left, 1e-3f)
        assertEquals(216f, r.top, 1e-3f)
        assertEquals(702f, r.right, 1e-3f)
        assertEquals(432f, r.bottom, 1e-3f)
    }

    @Test
    fun nearlySameAspectIsNotLetterboxed() {
        // 2340x1080 frame shown in a 2340x1076 window (rounding): stretch, do not add bars
        val m = FrameMapper(2340f, 1076f, 2340f / 1080f)
        assertEquals(0f, m.top, 0f)
        assertEquals(1076f, m.y(1f), 1e-3f)
    }

    @Test
    fun widerFrameGetsBarsTopAndBottom() {
        val m = FrameMapper(1080f, 1080f, 2f)
        assertEquals(1080f, m.width, 1e-3f)
        assertEquals(540f, m.height, 1e-3f)
        assertEquals(270f, m.top, 1e-3f)
        assertEquals(270f, m.y(0f), 1e-3f)
        assertEquals(810f, m.y(1f), 1e-3f)
    }

    @Test
    fun tallerFrameGetsBarsLeftAndRight() {
        val m = FrameMapper(2340f, 1080f, 1f)
        assertEquals(1080f, m.width, 1e-3f)
        assertEquals(630f, m.left, 1e-3f)
        assertEquals(630f, m.x(0f), 1e-3f)
        assertEquals(1710f, m.x(1f), 1e-3f)
    }

    @Test
    fun manualShift() {
        val m = FrameMapper(100f, 50f, 2f, dx = 3f, dy = -2f)
        assertEquals(53f, m.x(0.5f), 1e-4f)
        assertEquals(23f, m.y(0.5f), 1e-4f)
    }

    @Test
    fun overlapAndExitPoint() {
        val a = PxRect(0f, 0f, 10f, 10f)
        assertEquals(25f, a.overlap(PxRect(5f, 5f, 20f, 20f)), 1e-4f)
        assertEquals(0f, a.overlap(PxRect(10f, 0f, 20f, 10f)), 0f)
        val e = a.exitPoint(Pt(100f, 5f))
        assertEquals(10f, e.x, 1e-4f)
        assertEquals(5f, e.y, 1e-4f)
        val d = a.exitPoint(Pt(5f, -50f))
        assertEquals(5f, d.x, 1e-4f)
        assertEquals(0f, d.y, 1e-4f)
        assertEquals(a.center, a.exitPoint(a.center))
    }

    @Test
    fun bannerGoesTopUnlessTheMoveIsThere() {
        val table = PxRect(346f, 35f, 2014f, 795f)
        val top = BannerPlacement.place(table, 800f, 80f, emptyList(), 60f, 8f)
        assertEquals(68f, top.top, 1e-3f)                  // below the status chip
        assertEquals(table.center.x, top.center.x, 1e-3f)
        val avoidTop = listOf(PxRect(1000f, 50f, 1300f, 200f))
        val bottom = BannerPlacement.place(table, 800f, 80f, avoidTop, 60f, 8f)
        assertEquals(table.bottom - 8f, bottom.bottom, 1e-3f)
        val avoidBoth = listOf(PxRect(1000f, 50f, 1300f, 200f), PxRect(0f, 600f, 2340f, 800f))
        val either = BannerPlacement.place(table, 800f, 80f, avoidBoth, 60f, 8f)
        assertTrue(either.top < 300f)                       // less overlap on top
        val narrow = BannerPlacement.place(PxRect(0f, 0f, 300f, 500f), 800f, 80f, emptyList(), 0f, 8f)
        assertEquals(300f, narrow.width, 1e-3f)             // never wider than the table
    }

    @Test
    fun arrowRunsEdgeToEdgeAndBowsUp() {
        val src = PxRect(900f, 820f, 970f, 1000f)            // a rack tile
        val dst = PxRect(1050f, 330f, 1120f, 450f)           // a table cell
        val a = Arrow.between(src, dst, 2340f, 1080f, gap = 8f)
        assertNotNull(a)
        a!!
        // starts on the (inflated) source edge, ends on the (inflated) target edge
        assertTrue(abs(a.p0.y - (src.top - 8f)) < 1e-2f)
        assertTrue(abs(a.p1.y - (dst.bottom + 8f)) < 1e-2f)
        // the head's tip is the end of the curve, and the curve stays on screen
        assertEquals(a.p1, a.head(34f)[0])
        for (i in 0..20) {
            val p = a.at(i / 20f)
            assertTrue(p.x in 0f..2340f && p.y in 0f..1080f)
        }
        assertEquals(a.p0, a.at(0f))
        assertEquals(a.p1.x, a.at(1f).x, 1e-3f)
        assertEquals(a.p1.y, a.at(1f).y, 1e-3f)
    }

    @Test
    fun horizontalArrowBowsUpwards() {
        val a = Arrow.between(PxRect(100f, 500f, 170f, 600f), PxRect(1000f, 500f, 1070f, 600f), 2340f, 1080f)!!
        assertTrue(a.c.y < 550f)
    }

    @Test
    fun arrowAtTheTopEdgeStaysOnScreen() {
        val a = Arrow.between(PxRect(100f, 0f, 170f, 40f), PxRect(1500f, 0f, 1570f, 40f), 2340f, 1080f)!!
        assertTrue(a.c.y >= 0f)
        for (i in 0..20) assertTrue(a.at(i / 20f).y >= 0f)
    }

    @Test
    fun noArrowBetweenTheSamePlace() {
        val r = PxRect(100f, 100f, 170f, 200f)
        assertNull(Arrow.between(r, r, 2340f, 1080f))
    }

    @Test
    fun arrowHeadIsSymmetric() {
        val a = Arrow(Pt(0f, 0f), Pt(50f, 0f), Pt(100f, 0f))
        val h = a.head(20f)
        assertEquals(Pt(100f, 0f), h[0])
        assertEquals(80f, h[1].x, 1e-3f)
        assertEquals(80f, h[2].x, 1e-3f)
        assertEquals(-h[1].y, h[2].y, 1e-3f)
        assertEquals(11f, abs(h[1].y), 1e-3f)
    }

    @Test
    fun easeIsSmoothAndClamped() {
        assertEquals(0f, Arrow.ease(0f), 0f)
        assertEquals(1f, Arrow.ease(1f), 0f)
        assertEquals(0.5f, Arrow.ease(0.5f), 1e-6f)
        assertEquals(0f, Arrow.ease(-3f), 0f)
        assertEquals(1f, Arrow.ease(7f), 0f)
        var last = -1f
        for (i in 0..100) {
            val v = Arrow.ease(i / 100f)
            assertTrue(v >= last)
            last = v
        }
    }
}
