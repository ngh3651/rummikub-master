package io.github.ngh3651.rummikubcoach

import org.json.JSONException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CoachFrameTest {

    private val full = """
        {"v": 1, "state": "guiding", "status": "1/3 단계",
         "summary": "추천: 3장 내기 · 3단계 (~15초)", "message": "좋아요 (1/3)",
         "step": {"index": 0, "total": 3, "text": "파랑 8을 표의 빈 칸으로", "tile": "파랑 8",
                  "src": [0.40, 0.80, 0.43, 0.95], "src_rack": true, "src_found": true,
                  "dst": [0.45, 0.30, 0.48, 0.42], "dst_exact": false, "temporary": true},
         "button": {"kind": "confirm", "box": [0.8701, 0.7593, 0.941, 0.9796], "text": "✓ 눌러서 차례 끝내기"},
         "tiles": [[0.1, 0.1, 0.2, 0.2, "R5"], [0.3, 0.3, 0.4, 0.4]],
         "turn": {"active": 0, "seconds": 42}, "warn": "timer unreadable", "ms": 87}
    """.trimIndent()

    @Test
    fun parsesEveryField() {
        val f = CoachFrame.parse(full)
        assertEquals(CoachFrame.GUIDING, f.state)
        assertEquals("1/3 단계", f.status)
        assertEquals("추천: 3장 내기 · 3단계 (~15초)", f.summary)
        assertEquals("좋아요 (1/3)", f.message)
        assertEquals(0, f.activeSeat)
        assertEquals(42, f.seconds)
        assertEquals("timer unreadable", f.warn)
        assertEquals(87, f.ms)
        assertTrue(f.isMyTurn)

        val s = f.step!!
        assertEquals(0, s.index)
        assertEquals(3, s.total)
        assertEquals("1/3", s.progress)
        assertEquals("파랑 8", s.tile)
        assertEquals("파랑 8을 표의 빈 칸으로", s.text)
        assertEquals(FBox(0.40f, 0.80f, 0.43f, 0.95f), s.src)
        assertEquals(FBox(0.45f, 0.30f, 0.48f, 0.42f), s.dst)
        assertTrue(s.srcRack)
        assertTrue(s.srcFound)
        assertFalse(s.dstExact)
        assertTrue(s.temporary)

        val b = f.button!!
        assertEquals("confirm", b.kind)
        assertEquals("✓ 눌러서 차례 끝내기", b.text)
        assertEquals(0.8701f, b.box!!.x0, 1e-6f)
        assertEquals(0.9796f, b.box!!.y1, 1e-6f)

        assertEquals(2, f.tiles.size)
        assertEquals("R5", f.tiles[0].label)
        assertEquals("", f.tiles[1].label)
        assertEquals(FBox(0.3f, 0.3f, 0.4f, 0.4f), f.tiles[1].box)
    }

    @Test
    fun emptyObjectGivesDefaults() {
        val f = CoachFrame.parse("{}")
        assertEquals(CoachFrame.WAITING, f.state)
        assertEquals("", f.status)
        assertNull(f.summary)
        assertNull(f.message)
        assertNull(f.step)
        assertNull(f.button)
        assertTrue(f.tiles.isEmpty())
        assertNull(f.activeSeat)
        assertNull(f.seconds)
        assertNull(f.warn)
        assertEquals(0, f.ms)
        assertFalse(f.isMyTurn)
    }

    @Test
    fun nullsAndEmptyStringsAreMissing() {
        val f = CoachFrame.parse(
            """{"state": "draw", "status": "", "summary": null, "message": null, "step": null,
                "button": null, "tiles": null, "turn": {"active": null, "seconds": null}, "warn": null}""",
        )
        assertEquals(CoachFrame.DRAW, f.state)
        assertEquals("", f.status)
        assertNull(f.summary)
        assertNull(f.message)
        assertNull(f.step)
        assertNull(f.button)
        assertTrue(f.tiles.isEmpty())
        assertNull(f.activeSeat)
        assertNull(f.seconds)
        assertNull(f.warn)
    }

    @Test
    fun unknownStateIsWaiting() {
        assertEquals(CoachFrame.WAITING, CoachFrame.parse("""{"state": "thinking"}""").state)
        assertEquals(CoachFrame.WAITING, CoachFrame.parse("""{"state": 3}""").state)
        for (s in listOf("waiting", "my_turn", "guiding", "draw", "done", "error")) {
            assertEquals(s, CoachFrame.parse("""{"state": "$s"}""").state)
        }
    }

    @Test
    fun badBoxesAreDropped() {
        val f = CoachFrame.parse(
            """{"state": "guiding",
                "step": {"index": 1, "total": 2, "src": [0.1, 0.2], "dst": ["a", 0, 1, 1]},
                "button": {"kind": "draw", "box": null},
                "tiles": [[0.1, 0.1, 0.2, 0.2, "K1"], "bad", [1, 2], null, [0.5, 0.5, 0.6, "x", "R1"]]}""",
        )
        val s = f.step!!
        assertNull(s.src)
        assertNull(s.dst)
        assertEquals("2/2", s.progress)
        assertTrue(s.dstExact)                       // default when missing
        assertFalse(s.srcRack)
        assertTrue(s.srcFound)
        assertNull(f.button!!.box)
        assertNull(f.button!!.text)
        assertEquals(1, f.tiles.size)
        assertEquals("K1", f.tiles[0].label)
    }

    @Test
    fun cornersAreNormalised() {
        val f = CoachFrame.parse("""{"step": {"src": [0.5, 0.6, 0.1, 0.2], "dst": [0, 0, 1, 1]}}""")
        assertEquals(FBox(0.1f, 0.2f, 0.5f, 0.6f), f.step!!.src)
        val b = f.step!!.src!!
        assertEquals(0.3f, b.cx, 1e-6f)
        assertEquals(0.4f, b.cy, 1e-6f)
        assertEquals(0.4f, b.width, 1e-6f)
        assertEquals(0.4f, b.height, 1e-6f)
    }

    @Test
    fun tileNotSeenIsKept() {
        val f = CoachFrame.parse("""{"state": "guiding", "step": {"tile": "빨강 3", "src_rack": true, "src_found": false}}""")
        assertFalse(f.step!!.srcFound)
        assertTrue(f.step!!.srcRack)
    }

    @Test
    fun progressNeverShowsMoreDoneThanTotal() {
        assertEquals("1/1", CoachFrame.parse("""{"step": {"index": 0, "total": 0}}""").step!!.progress)
        assertEquals("3/3", CoachFrame.parse("""{"step": {"index": 2, "total": 1}}""").step!!.progress)
    }

    @Test
    fun myTurnStates() {
        assertTrue(CoachFrame.parse("""{"state": "my_turn"}""").isMyTurn)
        assertTrue(CoachFrame.parse("""{"state": "done"}""").isMyTurn)
        assertFalse(CoachFrame.parse("""{"state": "error"}""").isMyTurn)
    }

    @Test(expected = JSONException::class)
    fun notJsonThrows() {
        CoachFrame.parse("Traceback (most recent call last)")
    }

    @Test
    fun fboxFromNull() {
        assertNull(FBox.from(null))
        assertNotNull(CoachFrame.parse("""{"tiles": [[0, 0, 0, 0]]}""").tiles.firstOrNull())
    }
}
