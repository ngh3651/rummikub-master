package io.github.ngh3651.rummikubcoach

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.view.View
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.abs

/**
 * Renders the overlay for made-up coach answers on top of a drawn stand-in of the game table
 * (2340x1080, like the Galaxy S25 in landscape) and saves PNGs, so the look can be checked
 * without a phone. The checks look for the guidance colours where they belong.
 */
@RunWith(AndroidJUnit4::class)
class OverlayRenderTest {

    private val m = FrameMapper(W.toFloat(), H.toFloat(), W.toFloat() / H)

    // ------------------------------------------------------------------------------ made-up game
    /** Cell (row, col) of the table's 6 x 20 grid. */
    private fun cell(row: Int, col: Int): FBox {
        val t = AppLayout.TABLE
        val cw = t.width / 20f
        val ch = t.height / 6f
        return FBox(t.x0 + col * cw + 0.002f, t.y0 + row * ch + 0.008f, t.x0 + (col + 1) * cw - 0.002f, t.y0 + (row + 1) * ch - 0.008f)
    }

    /** Slot (row, col) of the rack's 2 x 10 grid. */
    private fun slot(row: Int, col: Int): FBox {
        val x0 = RACK.x0 + col * RACK_PITCH + 0.004f
        val y0 = RACK.y0 + row * (RACK.height / 2f) + 0.010f
        return FBox(x0, y0, x0 + RACK_PITCH - 0.008f, y0 + RACK.height / 2f - 0.020f)
    }

    private val tableTiles = listOf(
        cell(1, 3) to "R4", cell(1, 4) to "R5", cell(1, 5) to "R6",
        cell(2, 6) to "B6", cell(2, 7) to "B7",
        cell(4, 2) to "K9", cell(4, 3) to "R9", cell(4, 4) to "Y9",
    )
    private val rackTiles = (0 until 10).map { slot(0, it) to listOf("K1", "R2", "Y3", "B8", "K10", "Y11", "R12", "B13", "Y5", "K7")[it] } +
        (0 until 6).map { slot(1, it) to listOf("B2", "R3", "Y7", "K8", "R11", "Y13")[it] }

    private fun background(): Bitmap {
        val bmp = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888)
        val c = Canvas(bmp)
        val p = Paint(Paint.ANTI_ALIAS_FLAG)
        c.drawColor(Color.rgb(15, 45, 100))
        p.color = Color.rgb(24, 66, 132)
        c.drawRect(rf(m.rect(AppLayout.TABLE)), p)
        p.color = Color.rgb(92, 62, 38)
        c.drawRoundRect(rf(m.rect(RACK_AREA)), 18f, 18f, p)
        // the players' pictures on the left, the + / ✓ button on the right
        p.color = Color.rgb(70, 90, 140)
        for (cy in listOf(0.117f, 0.344f, 0.569f, 0.873f)) c.drawCircle(0.092f * W, cy * H, 0.078f * H, p)
        p.color = Color.rgb(46, 160, 67)
        val btn = m.rect(DRAW_BUTTON)
        c.drawRoundRect(rf(btn), 24f, 24f, p)
        p.color = Color.WHITE
        p.textSize = 90f
        p.typeface = Typeface.DEFAULT_BOLD
        p.textAlign = Paint.Align.CENTER
        c.drawText("+", btn.center.x, btn.center.y + 30f, p)
        for ((box, label) in tableTiles + rackTiles) drawTile(c, m.rect(box), label, p)
        return bmp
    }

    private fun drawTile(c: Canvas, r: PxRect, label: String, p: Paint) {
        p.color = Color.rgb(208, 204, 193)
        c.drawRoundRect(rf(r), 10f, 10f, p)
        p.color = when (label[0]) {
            'R' -> Color.rgb(185, 25, 27)
            'B' -> Color.rgb(26, 74, 238)
            'Y' -> Color.rgb(232, 135, 65)
            else -> Color.rgb(9, 9, 9)
        }
        p.textSize = 0.42f * r.height
        p.typeface = Typeface.DEFAULT_BOLD
        p.textAlign = Paint.Align.CENTER
        c.drawText(label.substring(1), r.center.x, r.top + 0.5f * r.height, p)
    }

    // ------------------------------------------------------------------------------ rendering
    /** Draws [json] with the overlay at a fixed animation time; saves the overlay over the made-up game. */
    private fun render(name: String, json: String, setup: (OverlayView) -> Unit = {}): Bitmap {
        val inst = InstrumentationRegistry.getInstrumentation()
        var overlay: Bitmap? = null
        inst.runOnMainSync {
            val v = OverlayView(inst.targetContext) { CLOCK_MS }
            v.frameAspect = W.toFloat() / H
            v.update(CoachFrame.parse(json))
            setup(v)
            v.measure(
                View.MeasureSpec.makeMeasureSpec(W, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(H, View.MeasureSpec.EXACTLY),
            )
            v.layout(0, 0, W, H)
            val bmp = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888)
            v.draw(Canvas(bmp))
            overlay = bmp
        }
        val drawn = overlay!!
        val shot = background()
        // the overlay window is shown at 80 % opacity (touches pass through only up to that)
        Canvas(shot).drawBitmap(drawn, 0f, 0f, Paint().apply { alpha = (255 * OverlayController.MAX_PASS_THROUGH_ALPHA).toInt() })
        TestOutput.png(name, shot)
        return drawn
    }

    /** Opaque pixels within [tol] of [color] in [r] (every other pixel and row). */
    private fun count(bmp: Bitmap, r: PxRect, color: Int, tol: Int = 40): Int {
        var n = 0
        val x0 = r.left.toInt().coerceIn(0, bmp.width - 1)
        val x1 = r.right.toInt().coerceIn(0, bmp.width - 1)
        val y0 = r.top.toInt().coerceIn(0, bmp.height - 1)
        val y1 = r.bottom.toInt().coerceIn(0, bmp.height - 1)
        for (y in y0..y1 step 2) for (x in x0..x1 step 2) {
            val p = bmp.getPixel(x, y)
            if (Color.alpha(p) > 150 &&
                abs(Color.red(p) - Color.red(color)) <= tol &&
                abs(Color.green(p) - Color.green(color)) <= tol &&
                abs(Color.blue(p) - Color.blue(color)) <= tol
            ) n++
        }
        return n
    }

    private fun box(b: FBox) = "[${b.x0}, ${b.y0}, ${b.x1}, ${b.y1}]"

    // ------------------------------------------------------------------------------ states
    @Test
    fun guidingFromRackToTable() {
        val src = slot(0, 3)
        val dst = cell(2, 8)
        val out = render(
            "01_guiding_rack_to_table",
            """{"v": 1, "state": "guiding", "status": "1/3 단계", "summary": "추천: 3장 내기 · 3단계 (~15초)",
                "step": {"index": 0, "total": 3, "text": "랙의 파랑 8을 표의 파랑 6 7 옆으로", "tile": "파랑 8",
                         "src": ${box(src)}, "src_rack": true, "src_found": true,
                         "dst": ${box(dst)}, "dst_exact": true, "temporary": false},
                "turn": {"active": 0, "seconds": 41}, "ms": 85}""",
        )
        assertTrue("amber glow around the tile", count(out, m.rect(src).inflate(30f), OverlayView.COLOR_SOURCE) > 80)
        assertTrue("cyan outline on the target", count(out, m.rect(dst).inflate(6f), OverlayView.COLOR_TARGET) > 40)
        val between = PxRect(m.x(src.x0) - 200f, m.y(dst.y1), m.x(dst.x1) + 200f, m.y(src.y0))
        assertTrue("yellow arrow between them", count(out, between, OverlayView.COLOR_ARROW) > 40)
    }

    @Test
    fun guidingOnTheTableTemporaryMove() {
        val src = cell(1, 5)
        val dst = cell(4, 12)
        val out = render(
            "02_guiding_table_to_table_temporary",
            """{"v": 1, "state": "guiding", "status": "2/4 단계",
                "step": {"index": 1, "total": 4, "text": "빨강 6을 잠시 아래 빈 곳으로", "tile": "빨강 6",
                         "src": ${box(src)}, "src_rack": false,
                         "dst": ${box(dst)}, "dst_exact": true, "temporary": true}}""",
        )
        assertTrue(count(out, m.rect(src).inflate(30f), OverlayView.COLOR_SOURCE) > 80)
        assertTrue(count(out, m.rect(dst).inflate(6f), OverlayView.COLOR_TARGET) > 40)
    }

    @Test
    fun firstTileWithAGuessedTarget() {
        val src = slot(1, 4)
        val dst = cell(3, 10)
        val out = render(
            "03_first_tile_inexact_target",
            """{"v": 1, "state": "guiding", "status": "1/3 단계", "summary": "추천: 첫 등록 30점 · 3단계",
                "step": {"index": 0, "total": 3, "text": "빨강 11부터 내려놓으세요", "tile": "빨강 11",
                         "src": ${box(src)}, "src_rack": true,
                         "dst": ${box(dst)}, "dst_exact": false, "temporary": false}}""",
        )
        assertTrue(count(out, m.rect(src).inflate(30f), OverlayView.COLOR_SOURCE) > 80)
        // the guessed target is drawn bigger than the cell
        val big = m.rect(dst).let { it.inflate(0.6f * it.width, 0.35f * it.height) }
        assertTrue(count(out, big.inflate(6f), OverlayView.COLOR_TARGET) > 60)
    }

    @Test
    fun drawButton() {
        val out = render(
            "04_draw_button",
            """{"v": 1, "state": "draw", "status": "먹기 추천", "summary": "추천: 한 장 먹기\n낼 수 있는 조합이 없어요",
                "button": {"kind": "draw", "box": ${box(DRAW_BUTTON)}, "text": "+ 눌러서 한 장 먹기"}}""",
        )
        assertTrue("orange ring on the + button", count(out, m.rect(DRAW_BUTTON).inflate(30f), OverlayView.COLOR_DRAW) > 80)
    }

    @Test
    fun confirmButtonAndMessage() {
        val out = render(
            "05_confirm_button",
            """{"v": 1, "state": "done", "status": "다 놓았어요 · ✓ 누르기", "message": "좋아요 (3/3)",
                "button": {"kind": "confirm", "box": ${box(CONFIRM_BUTTON)}, "text": "✓ 눌러서 차례 끝내기"}}""",
        )
        assertTrue("green ring on the ✓ button", count(out, m.rect(CONFIRM_BUTTON).inflate(30f), OverlayView.COLOR_CONFIRM) > 80)
    }

    @Test
    fun debugTiles() {
        val tiles = (tableTiles + rackTiles).joinToString(",") { (b, l) -> "[${b.x0}, ${b.y0}, ${b.x1}, ${b.y1}, \"$l\"]" }
        val out = render("06_debug_tiles", """{"v": 1, "state": "waiting", "status": "상대 차례", "tiles": [$tiles]}""")
        val first = m.rect(tableTiles[0].first)
        assertTrue("green outline on a read tile", count(out, first.inflate(4f), OverlayView.COLOR_DEBUG) > 20)
    }

    @Test
    fun tileNotSeenPointsAtTheRack() {
        val dst = cell(2, 8)
        val out = render(
            "07_tile_not_seen_on_rack",
            """{"v": 1, "state": "guiding", "status": "1/2 단계",
                "step": {"index": 0, "total": 2, "text": "랙의 노랑 4를 표로", "tile": "노랑 4",
                         "src": ${box(RACK_AREA)}, "src_rack": true, "src_found": false,
                         "dst": ${box(dst)}, "dst_exact": true}}""",
        )
        assertTrue(count(out, m.rect(RACK_AREA).inflate(12f), OverlayView.COLOR_SOURCE) > 40)
    }

    @Test
    fun hiddenGuidanceKeepsOnlyTheChip() {
        val src = slot(0, 3)
        val out = render(
            "08_guidance_hidden",
            """{"v": 1, "state": "guiding", "status": "1/3 단계",
                "step": {"index": 0, "total": 3, "text": "x", "tile": "파랑 8", "src": ${box(src)}, "src_rack": true,
                         "dst": ${box(cell(2, 8))}}}""",
        ) { it.guidanceHidden = true }
        assertEquals(0, count(out, m.rect(src).inflate(30f), OverlayView.COLOR_SOURCE, tol = 20))
        assertTrue("the status chip stays", count(out, PxRect(W / 2f - 60f, 8f, W / 2f + 60f, 40f), Color.BLACK, tol = 60) > 10)
    }

    companion object {
        private const val W = 2340
        private const val H = 1080
        private const val CLOCK_MS = 1_000_300L
        private val RACK = FBox(0.27944f, 0.74074f, 0.71876f, 0.99815f)
        private val RACK_AREA = FBox(0.19103f, 0.74074f, 0.80726f, 0.99815f)
        private const val RACK_PITCH = 0.044017f
        private val DRAW_BUTTON = FBox(0.8705f, 0.6074f, 0.9406f, 0.9796f)
        private val CONFIRM_BUTTON = FBox(0.8701f, 0.7593f, 0.941f, 0.9796f)

        private fun rf(r: PxRect) = RectF(r.left, r.top, r.right, r.bottom)
    }
}
