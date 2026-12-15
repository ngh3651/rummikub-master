package io.github.ngh3651.rummikubcoach

import android.content.Context
import android.content.SharedPreferences

/** The few settings the player can change (saved between launches). */
class Prefs(context: Context) {
    private val sp: SharedPreferences =
        context.applicationContext.getSharedPreferences("coach", Context.MODE_PRIVATE)

    var players: Int
        get() = sp.getInt(KEY_PLAYERS, 2).coerceIn(2, 4)
        set(v) = sp.edit().putInt(KEY_PLAYERS, v.coerceIn(2, 4)).apply()

    var turnSeconds: Int
        get() = sp.getInt(KEY_TURN, 60)
        set(v) = sp.edit().putInt(KEY_TURN, v).apply()

    /** "I have already made my 30-point initial meld" (when the coach starts mid-game). */
    var melded: Boolean
        get() = sp.getBoolean(KEY_MELDED, false)
        set(v) = sp.edit().putBoolean(KEY_MELDED, v).apply()

    /** Outline every recognised tile (to check that the drawing lines up with the game). */
    var debug: Boolean
        get() = sp.getBoolean(KEY_DEBUG, false)
        set(v) = sp.edit().putBoolean(KEY_DEBUG, v).apply()

    /** Where the player last dragged the floating button (pixels; -1 = default place). */
    var bubbleX: Int
        get() = sp.getInt(KEY_BUBBLE_X, -1)
        set(v) = sp.edit().putInt(KEY_BUBBLE_X, v).apply()
    var bubbleY: Int
        get() = sp.getInt(KEY_BUBBLE_Y, -1)
        set(v) = sp.edit().putInt(KEY_BUBBLE_Y, v).apply()

    fun settings() = CoachSettings(players, turnSeconds, melded, debug)

    companion object {
        private const val KEY_PLAYERS = "players"
        private const val KEY_TURN = "turn_seconds"
        private const val KEY_MELDED = "melded"
        private const val KEY_DEBUG = "debug"
        private const val KEY_BUBBLE_X = "bubble_x"
        private const val KEY_BUBBLE_Y = "bubble_y"
    }
}
