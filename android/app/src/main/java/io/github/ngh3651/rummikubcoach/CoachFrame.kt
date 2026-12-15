package io.github.ngh3651.rummikubcoach

import org.json.JSONArray
import org.json.JSONObject

/**
 * What the Python coach (`rummikub.coach.mobile.PhoneCoach.feed`) says about one frame.
 *
 * Every box is `[x0, y0, x1, y1]` as fractions (0..1) of the captured frame. Every field is
 * optional when parsing: a missing or malformed field never stops the overlay.
 */
data class CoachFrame(
    val state: String = WAITING,
    val status: String = "",
    val summary: String? = null,
    val message: String? = null,
    val step: Step? = null,
    val button: Button? = null,
    val tiles: List<TileMark> = emptyList(),
    val activeSeat: Int? = null,
    val seconds: Int? = null,
    val warn: String? = null,
    val ms: Int = 0,
) {
    /** One drag: touch the tile at [src] and drop it on [dst]. */
    data class Step(
        val index: Int,
        val total: Int,
        val text: String,
        val tile: String,
        val src: FBox?,
        val srcRack: Boolean,
        val dst: FBox?,
        val dstExact: Boolean,
        val temporary: Boolean,
        /** False when the coach did not see the tile itself: [src] is then where to look (e.g. the rack). */
        val srcFound: Boolean = true,
    ) {
        /** "2/5" (1-based, as shown to the player). */
        val progress: String get() = "${index + 1}/${maxOf(total, index + 1)}"
    }

    /** A button of the game to press: [kind] is "draw" (the + button) or "confirm" (the ✓ button). */
    data class Button(val kind: String, val box: FBox?, val text: String?)

    /** A recognised tile (debug view). */
    data class TileMark(val box: FBox, val label: String)

    val isMyTurn: Boolean get() = state == MY_TURN || state == GUIDING || state == DRAW || state == DONE

    companion object {
        const val WAITING = "waiting"
        const val MY_TURN = "my_turn"
        const val GUIDING = "guiding"
        const val DRAW = "draw"
        const val DONE = "done"
        const val ERROR = "error"
        private val KNOWN = setOf(WAITING, MY_TURN, GUIDING, DRAW, DONE, ERROR)

        /** Parses the coach's JSON; throws only if the text is not a JSON object at all. */
        fun parse(json: String): CoachFrame {
            val o = JSONObject(json)
            val state = o.str("state")?.takeIf { it in KNOWN } ?: WAITING
            val turn = o.optJSONObject("turn")
            return CoachFrame(
                state = state,
                status = o.str("status") ?: "",
                summary = o.str("summary"),
                message = o.str("message"),
                step = o.optJSONObject("step")?.let(::parseStep),
                button = o.optJSONObject("button")?.let(::parseButton),
                tiles = parseTiles(o.optJSONArray("tiles")),
                activeSeat = turn?.intOrNull("active"),
                seconds = turn?.intOrNull("seconds"),
                warn = o.str("warn"),
                ms = o.intOrNull("ms") ?: 0,
            )
        }

        private fun parseStep(s: JSONObject): Step = Step(
            index = s.intOrNull("index") ?: 0,
            total = s.intOrNull("total") ?: 0,
            text = s.str("text") ?: "",
            tile = s.str("tile") ?: "",
            src = FBox.from(s.optJSONArray("src")),
            srcRack = s.optBoolean("src_rack", false),
            dst = FBox.from(s.optJSONArray("dst")),
            dstExact = s.optBoolean("dst_exact", true),
            temporary = s.optBoolean("temporary", false),
            srcFound = s.optBoolean("src_found", true),
        )

        private fun parseButton(b: JSONObject): Button =
            Button(b.str("kind") ?: "", FBox.from(b.optJSONArray("box")), b.str("text"))

        private fun parseTiles(a: JSONArray?): List<TileMark> {
            if (a == null) return emptyList()
            val out = ArrayList<TileMark>(a.length())
            for (i in 0 until a.length()) {
                val t = a.optJSONArray(i) ?: continue
                val box = FBox.from(t) ?: continue
                out.add(TileMark(box, if (t.length() > 4 && !t.isNull(4)) t.optString(4) else ""))
            }
            return out
        }
    }
}

/** A rectangle as fractions (0..1) of the captured frame's width and height. */
data class FBox(val x0: Float, val y0: Float, val x1: Float, val y1: Float) {
    val cx: Float get() = (x0 + x1) / 2f
    val cy: Float get() = (y0 + y1) / 2f
    val width: Float get() = x1 - x0
    val height: Float get() = y1 - y0

    companion object {
        /** `[x0, y0, x1, y1]`; null unless there are four finite numbers. Corners may come in any order. */
        fun from(a: JSONArray?): FBox? {
            if (a == null || a.length() < 4) return null
            val v = FloatArray(4) { a.optDouble(it, Double.NaN).toFloat() }
            if (v.any { it.isNaN() || it.isInfinite() }) return null
            return FBox(minOf(v[0], v[2]), minOf(v[1], v[3]), maxOf(v[0], v[2]), maxOf(v[1], v[3]))
        }
    }
}

/** A string field; null when missing, JSON null or empty (org.json differs between Android and the JVM here). */
private fun JSONObject.str(key: String): String? =
    if (isNull(key)) null else optString(key, "").takeIf { it.isNotEmpty() }

private fun JSONObject.intOrNull(key: String): Int? =
    if (isNull(key)) null else (opt(key) as? Number)?.toInt()
