package io.github.ngh3651.rummikubcoach

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/* Pure geometry for the overlay (no Android types, so it is unit-tested on the JVM). */

data class Pt(val x: Float, val y: Float) {
    operator fun plus(o: Pt) = Pt(x + o.x, y + o.y)
    operator fun minus(o: Pt) = Pt(x - o.x, y - o.y)
    operator fun times(k: Float) = Pt(x * k, y * k)
    val length: Float get() = hypot(x, y)
    fun normalized(): Pt {
        val l = length
        return if (l < 1e-6f) Pt(0f, 0f) else Pt(x / l, y / l)
    }
}

data class PxRect(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    val width: Float get() = right - left
    val height: Float get() = bottom - top
    val center: Pt get() = Pt((left + right) / 2f, (top + bottom) / 2f)

    fun inflate(d: Float) = PxRect(left - d, top - d, right + d, bottom + d)
    fun inflate(dx: Float, dy: Float) = PxRect(left - dx, top - dy, right + dx, bottom + dy)
    fun offset(dx: Float, dy: Float) = PxRect(left + dx, top + dy, right + dx, bottom + dy)
    fun contains(p: Pt) = p.x in left..right && p.y in top..bottom

    /** Area shared with [o] (0 when they do not overlap). */
    fun overlap(o: PxRect): Float {
        val w = min(right, o.right) - max(left, o.left)
        val h = min(bottom, o.bottom) - max(top, o.top)
        return if (w > 0f && h > 0f) w * h else 0f
    }

    /** Where the ray from the centre towards [toward] leaves this rectangle. */
    fun exitPoint(toward: Pt): Pt {
        val c = center
        val d = toward - c
        if (abs(d.x) < 1e-6f && abs(d.y) < 1e-6f) return c
        val sx = if (abs(d.x) < 1e-6f) Float.MAX_VALUE else (width / 2f) / abs(d.x)
        val sy = if (abs(d.y) < 1e-6f) Float.MAX_VALUE else (height / 2f) / abs(d.y)
        val s = min(sx, sy)
        return c + d * s
    }
}

/**
 * Maps frame fractions to overlay pixels. The captured frame is fitted into the view
 * (centred, aspect kept); when the capture is the whole display - the normal case, the game
 * runs full screen in landscape - this is simply `x = fx * viewWidth`, `y = fy * viewHeight`.
 * [dx]/[dy] shift everything (manual correction, in pixels).
 */
class FrameMapper(
    val viewW: Float,
    val viewH: Float,
    frameAspect: Float,
    private val dx: Float = 0f,
    private val dy: Float = 0f,
) {
    val left: Float
    val top: Float
    val width: Float
    val height: Float

    init {
        val viewAspect = if (viewH > 0f) viewW / viewH else 1f
        when {
            frameAspect <= 0f || viewW <= 0f || viewH <= 0f ||
                abs(viewAspect - frameAspect) <= 0.01f * frameAspect -> {
                left = 0f; top = 0f; width = viewW; height = viewH
            }
            frameAspect > viewAspect -> {          // frame is wider: full width, bars top and bottom
                width = viewW; height = viewW / frameAspect; left = 0f; top = (viewH - height) / 2f
            }
            else -> {                               // frame is taller: full height, bars left and right
                height = viewH; width = viewH * frameAspect; top = 0f; left = (viewW - width) / 2f
            }
        }
    }

    fun x(f: Float) = left + f * width + dx
    fun y(f: Float) = top + f * height + dy
    fun rect(b: FBox) = PxRect(x(b.x0), y(b.y0), x(b.x1), y(b.y1))
}

/** Fixed places on the official app's screen (frame fractions, from profiles/rummikub_app_2340x1080.json). */
object AppLayout {
    /** The table (board) area. */
    val TABLE = FBox(0.148f, 0.032f, 0.861f, 0.736f)
}

object BannerPlacement {
    /**
     * Rectangle for the step banner: a strip of height [bannerH] and width [bannerW] centred on
     * the table, at its top edge (below the status chip) or its bottom edge, whichever covers
     * less of [avoid] (the tile to touch, the target cell, the arrow). Ties go to the top.
     */
    fun place(table: PxRect, bannerW: Float, bannerH: Float, avoid: List<PxRect>, topLimit: Float, margin: Float): PxRect {
        val w = min(bannerW, table.width)
        val left = table.center.x - w / 2f
        val topY = max(table.top + margin, topLimit + margin)
        val top = PxRect(left, topY, left + w, topY + bannerH)
        val bottomY = table.bottom - margin - bannerH
        val bottom = PxRect(left, bottomY, left + w, bottomY + bannerH)
        val costTop = avoid.sumOf { it.overlap(top).toDouble() }
        val costBottom = avoid.sumOf { it.overlap(bottom).toDouble() }
        return if (costBottom < costTop) bottom else top
    }
}

/** A quadratic Bézier curve p0 -> p1 with control point c: the drag arrow. */
class Arrow(val p0: Pt, val c: Pt, val p1: Pt) {
    fun at(t: Float): Pt {
        val u = 1f - t
        return p0 * (u * u) + c * (2f * u * t) + p1 * (t * t)
    }

    /** Direction of travel at [t] (not normalised). */
    fun tangent(t: Float): Pt = (c - p0) * (2f * (1f - t)) + (p1 - c) * (2f * t)

    /** Arrowhead triangle (tip, left, right) of length [size] at the end of the curve. */
    fun head(size: Float): List<Pt> {
        val d = tangent(1f).normalized().let { if (it.length == 0f) (p1 - p0).normalized() else it }
        val n = Pt(-d.y, d.x)
        val base = p1 - d * size
        return listOf(p1, base + n * (size * 0.55f), base - n * (size * 0.55f))
    }

    companion object {
        /**
         * Arrow from the edge of [src] to the edge of [dst] (so neither tile is covered), bowing
         * sideways by a quarter of its length, upwards when that keeps it on screen.
         */
        fun between(src: PxRect, dst: PxRect, viewW: Float, viewH: Float, gap: Float = 6f): Arrow? {
            val a0 = src.inflate(gap).exitPoint(dst.center)
            val a1 = dst.inflate(gap).exitPoint(src.center)
            val d = a1 - a0
            val len = d.length
            if (len < 4f) return null
            // perpendicular, pointing up (screen y grows downwards); for a vertical segment, towards the middle
            var n = Pt(d.y, -d.x).normalized()
            if (abs(n.y) < 1e-3f) n = if ((a0.x + a1.x) / 2f > viewW / 2f) Pt(-1f, 0f) else Pt(1f, 0f)
            else if (n.y > 0f) n = n * -1f
            val bow = min(0.25f * len, 0.18f * max(viewH, 1f))
            val mid = (a0 + a1) * 0.5f
            var c = mid + n * bow
            if (c.x < 0f || c.x > viewW || c.y < 0f || c.y > viewH) c = mid - n * bow   // stay on screen
            c = Pt(c.x.coerceIn(0f, viewW), c.y.coerceIn(0f, viewH))
            return Arrow(a0, c, a1)
        }

        /** Smooth start and stop for the "ghost" tile that travels along the arrow. */
        fun ease(t: Float): Float {
            val x = t.coerceIn(0f, 1f)
            return x * x * (3f - 2f * x)
        }
    }
}
