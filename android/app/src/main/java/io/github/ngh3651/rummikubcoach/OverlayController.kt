package io.github.ngh3651.rummikubcoach

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import kotlin.math.abs
import kotlin.math.min

/**
 * The two windows the coach puts over the game:
 *
 * * a full-screen, touch-through drawing layer ([view]) at 80 % opacity - Android 12+ only lets
 *   touches pass through another app's overlay when it is at most 80 % opaque, and the player
 *   must still be able to drag tiles in the game;
 * * a small floating button: tap = hide/show the guidance, drag = move it, long press = stop.
 *
 * Everything here runs on the main thread.
 */
class OverlayController(
    private val context: Context,
    private val prefs: Prefs,
    private val onToggleGuidance: () -> Unit,
    private val onStopRequested: () -> Unit,
) {
    private val wm = context.getSystemService(WindowManager::class.java)
    val view = OverlayView(context)
    private var bubble: BubbleView? = null
    private var bubbleParams: WindowManager.LayoutParams? = null
    private var attached = false

    fun attach() {
        if (attached) return
        wm.addView(view, drawingParams())
        attached = true
        try {
            val b = BubbleView(context)
            val p = bubbleParams()
            wm.addView(b, p)
            bubble = b
            bubbleParams = p
        } catch (t: Throwable) {
            Log.w(TAG, "floating button not shown", t)
        }
    }

    fun detach() {
        if (!attached) return
        attached = false
        try {
            wm.removeView(view)
        } catch (_: Throwable) {
        }
        bubble?.let {
            try {
                wm.removeView(it)
            } catch (_: Throwable) {
            }
        }
        bubble = null
    }

    /** Blink capture: hide the drawing layer while a frame is grabbed. */
    fun setDrawingVisible(visible: Boolean) {
        view.visibility = if (visible) View.VISIBLE else View.INVISIBLE
    }

    fun setBubbleHiddenState(hidden: Boolean) {
        bubble?.guidanceHidden = hidden
        bubble?.invalidate()
    }

    private fun drawingParams(): WindowManager.LayoutParams {
        @Suppress("DEPRECATION")
        val flags = WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS or
            WindowManager.LayoutParams.FLAG_HARDWARE_ACCELERATED
        return WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            flags,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            title = "RummikubCoachOverlay"
            alpha = MAX_PASS_THROUGH_ALPHA
            setCutoutMode(this)
            if (Build.VERSION.SDK_INT >= 30) {
                fitInsetsTypes = 0
                isFitInsetsIgnoringVisibility = true
            }
        }
    }

    private fun bubbleParams(): WindowManager.LayoutParams {
        val size = (BUBBLE_DP * context.resources.displayMetrics.density).toInt()
        val metrics = context.resources.displayMetrics
        val defaultX = maxOf(metrics.widthPixels, metrics.heightPixels) - size - size / 4
        val defaultY = (0.12f * minOf(metrics.widthPixels, metrics.heightPixels)).toInt()
        return WindowManager.LayoutParams(
            size,
            size,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            // no FLAG_LAYOUT_NO_LIMITS: the window manager keeps the button on screen in any rotation
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            title = "RummikubCoachButton"
            x = if (prefs.bubbleX >= 0) prefs.bubbleX else defaultX
            y = if (prefs.bubbleY >= 0) prefs.bubbleY else defaultY
            setCutoutMode(this)
        }
    }

    private fun setCutoutMode(p: WindowManager.LayoutParams) {
        if (Build.VERSION.SDK_INT >= 30) {
            p.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
        } else if (Build.VERSION.SDK_INT >= 28) {
            p.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }
    }

    /** The floating button. */
    @SuppressLint("ViewConstructor")
    private inner class BubbleView(context: Context) : View(context) {
        var guidanceHidden = false
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        private val slop = ViewConfiguration.get(context).scaledTouchSlop
        private var downX = 0f
        private var downY = 0f
        private var startX = 0
        private var startY = 0
        private var downAt = 0L
        private var moved = false
        private var longPressed = false
        private val longPress = Runnable {
            if (!moved) {
                longPressed = true
                onStopRequested()
            }
        }

        override fun onDraw(canvas: Canvas) {
            val r = min(width, height) / 2f
            paint.style = Paint.Style.FILL
            paint.color = if (guidanceHidden) Color.argb(200, 90, 90, 90) else Color.argb(215, 255, 179, 0)
            canvas.drawCircle(width / 2f, height / 2f, r - 2f, paint)
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = r * 0.08f
            paint.color = Color.WHITE
            canvas.drawCircle(width / 2f, height / 2f, r - paint.strokeWidth, paint)
            // a small arrow (shown) or a dash (hidden)
            paint.strokeWidth = r * 0.14f
            paint.strokeCap = Paint.Cap.ROUND
            val cx = width / 2f
            val cy = height / 2f
            if (guidanceHidden) {
                canvas.drawLine(cx - r * 0.4f, cy, cx + r * 0.4f, cy, paint)
            } else {
                canvas.drawLine(cx - r * 0.4f, cy + r * 0.25f, cx + r * 0.3f, cy - r * 0.25f, paint)
                canvas.drawLine(cx + r * 0.3f, cy - r * 0.25f, cx + r * 0.3f, cy + r * 0.1f, paint)
                canvas.drawLine(cx + r * 0.3f, cy - r * 0.25f, cx - r * 0.05f, cy - r * 0.25f, paint)
            }
        }

        @SuppressLint("ClickableViewAccessibility")
        override fun onTouchEvent(e: MotionEvent): Boolean {
            val p = bubbleParams ?: return false
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downX = e.rawX
                    downY = e.rawY
                    startX = p.x
                    startY = p.y
                    downAt = SystemClock.uptimeMillis()
                    moved = false
                    longPressed = false
                    postDelayed(longPress, LONG_PRESS_MS)
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = e.rawX - downX
                    val dy = e.rawY - downY
                    if (!moved && (abs(dx) > slop || abs(dy) > slop)) {
                        moved = true
                        removeCallbacks(longPress)
                    }
                    if (moved) {
                        p.x = startX + dx.toInt()
                        p.y = startY + dy.toInt()
                        try {
                            wm.updateViewLayout(this, p)
                        } catch (_: Throwable) {
                        }
                    }
                }
                MotionEvent.ACTION_UP -> {
                    removeCallbacks(longPress)
                    if (moved) {
                        prefs.bubbleX = p.x
                        prefs.bubbleY = p.y
                    } else if (!longPressed && SystemClock.uptimeMillis() - downAt < LONG_PRESS_MS) {
                        onToggleGuidance()
                    }
                }
                MotionEvent.ACTION_CANCEL -> removeCallbacks(longPress)
            }
            return true
        }
    }

    companion object {
        private const val TAG = "RummikubCoach"
        /** InputManager.getMaximumObscuringOpacityForTouch() default (Android 12+). */
        const val MAX_PASS_THROUGH_ALPHA = 0.8f
        private const val BUBBLE_DP = 46f
        private const val LONG_PRESS_MS = 800L
    }
}
