package io.github.ngh3651.rummikubcoach

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.os.SystemClock
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import android.text.TextUtils
import android.view.View
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Draws the coach's guidance over the game:
 *
 * * the tile to touch glows (amber), the cell to drop it on has a moving dashed outline (cyan),
 *   a yellow arrow joins them and a faint "ghost" tile slides along it to show the drag,
 * * the + (draw) or ✓ (confirm) button of the game gets a pulsing ring with a label,
 * * a banner with the step text sits at the top or bottom edge of the table, wherever it covers
 *   less of the move; a small status chip sits at the top centre.
 *
 * The view never takes touches (its window is NOT_TOUCHABLE). [clock] is injectable so tests can
 * render a fixed animation phase.
 */
class OverlayView(
    context: Context,
    private val clock: () -> Long = { SystemClock.uptimeMillis() },
) : View(context) {

    var frame: CoachFrame? = null
        private set

    /** Width / height of the captured frame (the game screen). */
    var frameAspect: Float = 2340f / 1080f
        set(v) {
            if (v > 0f && field != v) {
                field = v
                invalidate()
            }
        }

    /** Replaces the coach's status in the chip ("준비 중…", "분석 중…"); null = the coach's own. */
    var localStatus: String? = null
        set(v) {
            if (field != v) {
                field = v
                invalidate()
            }
        }

    /** The player hid the guidance with the floating button: only the chip stays. */
    var guidanceHidden: Boolean = false
        set(v) {
            field = v
            invalidate()
        }

    /** Draw the magenta capture probe in the top-left corner (see LeakDetector). */
    var showProbe: Boolean = false
        set(v) {
            if (field != v) {
                field = v
                invalidate()
            }
        }

    /** False while the captured game is covered or in the background: draw only the chip. */
    var contentVisible: Boolean = true
        set(v) {
            field = v
            invalidate()
        }

    private var message: String? = null
    private var messageUntil = 0L
    private var messageColor = COLOR_MESSAGE_BG

    /** New output of the coach. */
    fun update(f: CoachFrame) {
        frame = f
        f.message?.let { showMessage(it) }
        invalidate()
    }

    /** A banner under the chip for a few seconds. */
    fun showMessage(text: String, millis: Long = 3500L, background: Int = COLOR_MESSAGE_BG) {
        message = text
        messageUntil = clock() + millis
        messageColor = background
        invalidate()
    }

    // ------------------------------------------------------------------------------ paints
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeJoin = Paint.Join.ROUND
        strokeCap = Paint.Cap.ROUND
    }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val text = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    private val probePaint = Paint().apply {
        style = Paint.Style.FILL
        color = Color.rgb(255, 0, 255)
    }
    private val path = Path()
    private val rectF = RectF()
    private val layouts = LinkedHashMap<String, StaticLayout>()

    // ------------------------------------------------------------------------------ drawing
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        val now = clock()
        val u = min(w, h) / 1080f                 // 1 unit = 1 px on a 1080-px-high landscape screen
        val m = FrameMapper(w, h, frameAspect)
        var animate = false

        if (showProbe) canvas.drawRect(0f, 0f, PROBE_SIZE, PROBE_SIZE, probePaint)

        val f = frame
        val chipBottom: Float
        if (f != null && contentVisible && !guidanceHidden) {
            if (f.tiles.isNotEmpty()) drawTiles(canvas, m, f.tiles, u)
            val avoid = ArrayList<PxRect>()
            f.step?.let {
                avoid += drawStep(canvas, m, it, now, u)
                animate = true
            }
            f.button?.let { b ->
                b.box?.let { box ->
                    drawButton(canvas, m.rect(box), b, now, u)
                    animate = true
                }
            }
            chipBottom = drawChip(canvas, chipText(f), u)
            val bannerText = bannerText(f)
            if (bannerText != null) {
                drawBanner(canvas, bannerText, m.rect(AppLayout.TABLE), avoid, chipBottom, u)
            }
        } else {
            chipBottom = drawChip(canvas, chipText(f), u)
        }

        val msg = message
        if (msg != null) {
            if (now < messageUntil) {
                drawPill(canvas, msg, w / 2f, chipBottom + 10f * u, 26f * u, messageColor, Color.WHITE,
                    0.7f * w, maxLines = 3)
                animate = true
            } else {
                message = null
            }
        }
        if (animate) postInvalidateDelayed(FRAME_MS)
    }

    private fun chipText(f: CoachFrame?): String {
        val base = localStatus ?: f?.status?.takeIf { it.isNotEmpty() } ?: "코치 준비 중"
        return when {
            f != null && !contentVisible -> "게임 화면이 가려졌어요"
            guidanceHidden -> "$base · 표시 숨김"
            else -> base
        }
    }

    private fun bannerText(f: CoachFrame): String? {
        val s = f.step
        if (s != null) {
            val head = if (s.temporary) "${s.progress} · 잠시 옮기기" else s.progress
            return if (s.text.isNotEmpty()) "$head · ${s.text}" else head
        }
        if (f.state == CoachFrame.DRAW || f.state == CoachFrame.MY_TURN) {
            return f.summary?.lines()?.filter { it.isNotBlank() }?.take(2)?.joinToString("\n")
        }
        return null
    }

    /** Returns the rectangles the banner should keep clear of. */
    private fun drawStep(c: Canvas, m: FrameMapper, s: CoachFrame.Step, now: Long, u: Float): List<PxRect> {
        val pulse = pulse(now, 1200L)
        val src = s.src?.let { m.rect(it) }
        val dstCell = s.dst?.let { m.rect(it) }
        val dst = if (dstCell != null && !s.dstExact) {
            dstCell.inflate(0.6f * dstCell.width, 0.35f * dstCell.height)
        } else {
            dstCell
        }
        if (dst != null) drawTarget(c, dst, s.dstExact, now, u)
        var arrow: Arrow? = null
        if (src != null && dst != null) {
            arrow = Arrow.between(src, dst, width.toFloat(), height.toFloat(), 8f * u)
            arrow?.let { drawArrow(c, it, u) }
        }
        if (src != null) {
            if (s.srcFound) drawSource(c, src, pulse, u) else drawSearchArea(c, src, now, u)
        }
        if (arrow != null && src != null && s.srcFound) drawGhost(c, arrow, src, now, u)
        if (src != null && s.tile.isNotEmpty()) {
            // the tile's name just above it (below it when there is no room above)
            val label = when {
                s.srcFound -> s.tile
                s.srcRack -> "${s.tile} · 랙에서 찾기"
                else -> "${s.tile} · 찾기"
            }
            val pillH = 40f * u
            val above = src.top - 14f * u - pillH
            val top = if (above > 4f * u) above else src.bottom + 14f * u
            drawPill(c, label, src.center.x, top, 24f * u, COLOR_SOURCE, Color.rgb(30, 20, 0), 0.4f * width)
        }
        val keep = ArrayList<PxRect>()
        src?.let { keep += it.inflate(24f * u) }
        dst?.let { keep += it.inflate(24f * u) }
        arrow?.let { a ->
            keep += PxRect(min(a.p0.x, min(a.c.x, a.p1.x)), min(a.p0.y, min(a.c.y, a.p1.y)),
                max(a.p0.x, max(a.c.x, a.p1.x)), max(a.p0.y, max(a.c.y, a.p1.y)))
        }
        return keep
    }

    private fun drawSource(c: Canvas, r: PxRect, pulse: Float, u: Float) {
        // soft glow: a few widening outlines that fade out, breathing with the pulse
        for (i in 0 until 3) {
            val grow = (6f + 7f * i) * u * (1f + 0.3f * pulse)
            stroke.strokeWidth = 7f * u
            stroke.color = withAlpha(COLOR_SOURCE, ((170 - 50 * i) * (0.5f + 0.5f * pulse)).toInt())
            roundRect(c, r.inflate(grow), 12f * u + grow, stroke)
        }
        stroke.strokeWidth = 6f * u
        stroke.color = COLOR_SOURCE
        roundRect(c, r.inflate(3f * u), 12f * u, stroke)
    }

    /** The coach knows the tile but did not see it: a dashed amber area to look in. */
    private fun drawSearchArea(c: Canvas, r: PxRect, now: Long, u: Float) {
        val dash = 14f * u
        val gap = 10f * u
        stroke.pathEffect = DashPathEffect(floatArrayOf(dash, gap), -((now % 1000L) / 1000f) * (dash + gap))
        stroke.strokeWidth = 5f * u
        stroke.color = COLOR_SOURCE
        roundRect(c, r.inflate(4f * u), 12f * u, stroke)
        stroke.pathEffect = null
    }

    private fun drawTarget(c: Canvas, r: PxRect, exact: Boolean, now: Long, u: Float) {
        fill.color = withAlpha(COLOR_TARGET, 50)
        roundRect(c, r, 12f * u, fill)
        val dash = 18f * u
        val gap = 11f * u
        stroke.pathEffect = DashPathEffect(floatArrayOf(dash, gap), -((now % 1000L) / 1000f) * (dash + gap))
        stroke.strokeWidth = 6f * u
        stroke.color = COLOR_TARGET
        roundRect(c, r, 12f * u, stroke)
        stroke.pathEffect = null
        if (!exact) {
            text.textSize = 26f * u
            text.color = COLOR_TARGET
            text.setShadowLayer(4f * u, 0f, 0f, Color.BLACK)
            val label = "빈 곳 아무 데나"
            val tw = text.measureText(label)
            c.drawText(label, r.center.x - tw / 2f, r.center.y + 9f * u, text)
            text.clearShadowLayer()
        }
    }

    private fun drawArrow(c: Canvas, a: Arrow, u: Float) {
        val head = 34f * u
        // stop the shaft inside the arrowhead (de Casteljau split of the curve at tEnd)
        val approxLen = (a.p1 - a.p0).length + 0.5f * ((a.c - a.p0).length + (a.p1 - a.c).length)
        val tEnd = (1f - 0.7f * head / max(approxLen, 1f)).coerceIn(0.5f, 1f)
        val c1 = a.p0 + (a.c - a.p0) * tEnd
        val end = a.at(tEnd)
        path.reset()
        path.moveTo(a.p0.x, a.p0.y)
        path.quadTo(c1.x, c1.y, end.x, end.y)
        stroke.strokeWidth = 15f * u
        stroke.color = withAlpha(Color.BLACK, 150)
        c.drawPath(path, stroke)
        stroke.strokeWidth = 8f * u
        stroke.color = COLOR_ARROW
        c.drawPath(path, stroke)

        val tri = a.head(head)
        path.reset()
        path.moveTo(tri[0].x, tri[0].y)
        path.lineTo(tri[1].x, tri[1].y)
        path.lineTo(tri[2].x, tri[2].y)
        path.close()
        fill.color = COLOR_ARROW
        c.drawPath(path, fill)
        stroke.strokeWidth = 3f * u
        stroke.color = withAlpha(Color.BLACK, 170)
        c.drawPath(path, stroke)
    }

    /** A translucent copy of the tile sliding along the arrow: "drag it like this". */
    private fun drawGhost(c: Canvas, a: Arrow, src: PxRect, now: Long, u: Float) {
        val cycle = 1900L
        val t = Arrow.ease(min(1f, (now % cycle) / 1500f))
        val p = a.at(t)
        val gw = 0.8f * src.width
        val gh = 0.8f * src.height
        val r = PxRect(p.x - gw / 2f, p.y - gh / 2f, p.x + gw / 2f, p.y + gh / 2f)
        val fade = if (t > 0.92f) (1f - t) / 0.08f else 1f
        fill.color = withAlpha(COLOR_SOURCE, (90 * fade).toInt())
        roundRect(c, r, 10f * u, fill)
        stroke.strokeWidth = 3f * u
        stroke.color = withAlpha(Color.WHITE, (200 * fade).toInt())
        roundRect(c, r, 10f * u, stroke)
    }

    private fun drawButton(c: Canvas, box: PxRect, b: CoachFrame.Button, now: Long, u: Float) {
        val pulse = pulse(now, 1000L)
        val color = if (b.kind == "confirm") COLOR_CONFIRM else COLOR_DRAW
        val ring = box.inflate((8f + 10f * pulse) * u)
        fill.color = withAlpha(color, (40 + 50 * pulse).toInt())
        roundRect(c, ring, 26f * u, fill)
        stroke.strokeWidth = 8f * u
        stroke.color = color
        roundRect(c, ring, 26f * u, stroke)
        val label = b.text ?: if (b.kind == "confirm") "다 놓았어요 · ✓ 누르기" else "먹기 추천 · + 누르기"
        // label to the left of the button (the game's buttons sit at the right edge)
        val size = 28f * u
        val maxW = 0.38f * width
        val l = layoutFor(label, size, maxW - 36f * u, maxLines = 3)
        val pw = l.width + 36f * u
        val ph = l.height + 22f * u
        val right = ring.left - 14f * u
        val left = max(4f * u, right - pw)
        val top = (box.center.y - ph / 2f).coerceIn(4f * u, max(4f * u, height - ph - 4f * u))
        drawLaidOut(c, l, PxRect(left, top, left + pw, top + ph), color, Color.rgb(20, 20, 20), min(ph / 2f, size))
    }

    private fun drawTiles(c: Canvas, m: FrameMapper, tiles: List<CoachFrame.TileMark>, u: Float) {
        stroke.strokeWidth = 2.5f * u
        stroke.color = COLOR_DEBUG
        text.textSize = 18f * u
        text.color = COLOR_DEBUG
        text.setShadowLayer(3f * u, 0f, 0f, Color.BLACK)
        for (t in tiles) {
            val r = m.rect(t.box)
            roundRect(c, r, 6f * u, stroke)
            if (t.label.isNotEmpty()) c.drawText(t.label, r.left + 2f * u, r.top - 4f * u, text)
        }
        text.clearShadowLayer()
    }

    /** The small status pill at the top centre; returns its bottom edge. */
    private fun drawChip(c: Canvas, s: String, u: Float): Float =
        drawPill(c, s, width / 2f, 6f * u, 24f * u, COLOR_CHIP_BG, Color.WHITE, 0.5f * width, maxLines = 1).bottom

    private fun drawBanner(c: Canvas, s: String, table: PxRect, avoid: List<PxRect>, chipBottom: Float, u: Float) {
        val size = 30f * u
        val maxW = min(0.66f * width, table.width)
        val l = layoutFor(s, size, maxW - 48f * u, maxLines = 3)
        val bw = l.width + 48f * u
        val bh = l.height + 28f * u
        val r = BannerPlacement.place(table, bw, bh, avoid, chipBottom, 8f * u)
        drawLaidOut(c, l, r, COLOR_BANNER_BG, Color.WHITE, 18f * u)
    }

    // ------------------------------------------------------------------------------ helpers
    private fun drawPill(
        c: Canvas, s: String, cx: Float, top: Float, size: Float, bg: Int, fg: Int, maxW: Float, maxLines: Int = 2,
    ): PxRect {
        val padX = 0.75f * size
        val padY = 0.35f * size
        val l = layoutFor(s, size, maxW - 2f * padX, maxLines)
        val w = l.width + 2f * padX
        val h = l.height + 2f * padY
        val r = PxRect(cx - w / 2f, top, cx + w / 2f, top + h)
        drawLaidOut(c, l, r, bg, fg, min(h / 2f, size))
        return r
    }

    /** Background [bg] (rounded by [radius]) with the text block [l] centred in it, in colour [fg]. */
    private fun drawLaidOut(c: Canvas, l: StaticLayout, r: PxRect, bg: Int, fg: Int, radius: Float) {
        fill.color = bg
        roundRect(c, r, radius, fill)
        l.paint.color = fg                     // the layout draws with its own (cached) paint
        c.save()
        c.translate(r.left + (r.width - l.width) / 2f, r.top + (r.height - l.height) / 2f)
        l.draw(c)
        c.restore()
    }

    /** A centred, wrapped text block exactly as wide as its longest line (cached). */
    private fun layoutFor(s: String, size: Float, maxWidth: Float, maxLines: Int): StaticLayout {
        val key = "$size|$maxWidth|$maxLines|$s"
        layouts[key]?.let { return it }
        text.textSize = size
        val widest = s.lines().maxOfOrNull { ceil(text.measureText(it)) } ?: 0f
        val w = max(1, min(widest, max(maxWidth, size)).toInt())
        val l = StaticLayout.Builder.obtain(s, 0, s.length, TextPaint(text), w)
            .setAlignment(Layout.Alignment.ALIGN_CENTER)
            .setIncludePad(false)
            .setMaxLines(maxLines)
            .setEllipsize(TextUtils.TruncateAt.END)
            .build()
        if (layouts.size > 40) layouts.remove(layouts.keys.first())
        layouts[key] = l
        return l
    }

    private fun roundRect(c: Canvas, r: PxRect, radius: Float, p: Paint) {
        rectF.set(r.left, r.top, r.right, r.bottom)
        c.drawRoundRect(rectF, radius, radius, p)
    }

    companion object {
        /** Side of the magenta capture probe, in pixels. */
        const val PROBE_SIZE = 8f
        private const val FRAME_MS = 33L

        val COLOR_SOURCE = Color.rgb(255, 193, 7)     // amber: the tile to touch
        val COLOR_TARGET = Color.rgb(0, 229, 255)     // cyan: where it goes
        val COLOR_ARROW = Color.rgb(255, 235, 59)     // yellow
        val COLOR_DRAW = Color.rgb(255, 145, 0)       // orange: the + (draw) button
        val COLOR_CONFIRM = Color.rgb(118, 255, 3)    // green: the ✓ button
        val COLOR_DEBUG = Color.rgb(105, 240, 174)
        val COLOR_CHIP_BG = Color.argb(185, 0, 0, 0)
        val COLOR_BANNER_BG = Color.argb(230, 16, 24, 46)
        val COLOR_MESSAGE_BG = Color.argb(235, 0, 77, 64)
        val COLOR_HINT_BG = Color.argb(240, 191, 54, 12)

        private fun withAlpha(color: Int, alpha: Int) = (color and 0x00FFFFFF) or (alpha.coerceIn(0, 255) shl 24)

        /** 0..1..0 over [period] ms. */
        private fun pulse(now: Long, period: Long): Float =
            0.5f + 0.5f * sin(2.0 * Math.PI * (now % period) / period).toFloat()
    }
}
