package io.github.ngh3651.rummikubcoach

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.PixelFormat
import android.graphics.Point
import android.graphics.drawable.Icon
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.Display
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

/**
 * Reads the game screen and keeps the overlay up to date.
 *
 * Threads:
 * * main: windows (overlay, floating button), notification, MediaProjection callbacks;
 * * "coach-capture": the ImageReader - grabs the newest frame every ~350 ms and shrinks it;
 * * "coach-python": the only thread that touches Python (start-up, then one feed at a time).
 *
 * A frame is only grabbed when Python is free, so a slow move calculation simply skips frames.
 * Nothing that goes wrong in here may crash the game session: every step catches and reports.
 */
class CoachService : Service() {

    private val main = Handler(Looper.getMainLooper())
    private lateinit var prefs: Prefs
    private var overlay: OverlayController? = null

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var captureThread: HandlerThread? = null
    @Volatile private var capture: Handler? = null

    // capture thread only
    private var reader: ImageReader? = null
    private var captureW = 0
    private var captureH = 0
    private var raw: ByteArray? = null

    private val python: ExecutorService = Executors.newSingleThreadExecutor { r -> Thread(r, "coach-python") }
    private var coach: PythonCoach? = null           // python thread only
    private var activeSettings: CoachSettings? = null // python thread only
    @Volatile private var pythonReady = false
    private val busy = AtomicBoolean(false)

    @Volatile private var contentVisible = true
    @Volatile private var guidanceHidden = false
    @Volatile private var blink = false
    @Volatile private var probeOn = false
    private val leak = LeakDetector()                 // capture thread only
    private var lastFrame: RgbFrame? = null           // capture thread only
    private var lastFedAt = 0L                        // capture thread only
    @Volatile private var probeX = PROBE_SAMPLE       // where the probe sits on screen (= in the capture)
    @Volatile private var probeY = PROBE_SAMPLE
    @Volatile private var overlayLandscape = false
    @Volatile private var stopped = false
    private var notificationText = "코치를 준비하고 있어요"
    private var lastState: String? = null
    private var lastErrorAt = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        prefs = Prefs(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                // first of all: startForegroundService() requires it, and getMediaProjection() needs it
                startInForeground()
                if (projection != null) return START_NOT_STICKY        // already coaching: keep it
                if (stopped) {                                          // this instance is shutting down
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                    return START_NOT_STICKY
                }
                val code = intent.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
                // the typed getParcelableExtra is unreliable on Android 13 (androidx uses it from 14 on)
                val data: Intent? = if (Build.VERSION.SDK_INT >= 34) {
                    intent.getParcelableExtra(EXTRA_DATA, Intent::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    intent.getParcelableExtra(EXTRA_DATA)
                }
                if (code != Activity.RESULT_OK || data == null) {
                    shutdown()
                } else {
                    try {
                        begin(code, data)
                        running = true
                    } catch (t: Throwable) {
                        Log.e(TAG, "could not start capturing", t)
                        shutdown()
                    }
                }
            }
            ACTION_STOP -> shutdown()
            // these only mean something while coaching; never leave a bare service behind
            ACTION_TOGGLE -> if (projection != null) toggleGuidance() else shutdown()
            ACTION_SETTINGS -> if (projection != null) applySettings() else shutdown()
            else -> if (projection == null) shutdown()                 // restarted without a projection
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        shutdown()
        super.onDestroy()
    }

    // ------------------------------------------------------------------------------ start / stop
    private fun begin(code: Int, data: Intent) {
        val mpm = getSystemService(MediaProjectionManager::class.java)
        val mp = mpm.getMediaProjection(code, data) ?: throw IllegalStateException("no media projection")
        projection = mp
        mp.registerCallback(projectionCallback, main)              // required before createVirtualDisplay (14+)

        val oc = OverlayController(this, prefs, ::toggleGuidance, ::shutdown)
        overlay = oc
        oc.view.addOnLayoutChangeListener { v, _, _, _, _, _, _, _, _ ->
            val loc = IntArray(2)
            v.getLocationOnScreen(loc)
            probeX = loc[0] + PROBE_SAMPLE
            probeY = loc[1] + PROBE_SAMPLE
            overlayLandscape = v.width > v.height
        }
        oc.attach()
        oc.view.localStatus = "준비 중… (처음 실행은 30초쯤 걸려요)"
        oc.view.showProbe = true
        probeOn = true

        val thread = HandlerThread("coach-capture").apply { start() }
        captureThread = thread
        val h = Handler(thread.looper)
        capture = h
        val (w, hgt) = landscapeSize()
        // The game is landscape-only, so the capture is landscape too. With "share one app"
        // (Android 14 QPR2+) onCapturedContentResize then reports the game's real size.
        val r = ImageReader.newInstance(w, hgt, PixelFormat.RGBA_8888, 2)
        reader = r
        captureW = w
        captureH = hgt
        virtualDisplay = mp.createVirtualDisplay(
            "rummikub-coach", w, hgt, resources.displayMetrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, r.surface, null, h,
        )
        oc.view.frameAspect = w.toFloat() / hgt

        python.execute { startPython() }
        h.postDelayed(tick, TICK_MS)
    }

    /** Idempotent; runs on the main thread. */
    private fun shutdown() {
        if (stopped) return
        stopped = true
        running = false
        pythonReady = false
        main.removeCallbacks(slowCheck)
        capture?.removeCallbacksAndMessages(null)
        try {
            overlay?.detach()
        } catch (_: Throwable) {
        }
        overlay = null
        try {
            virtualDisplay?.release()
        } catch (_: Throwable) {
        }
        virtualDisplay = null
        projection?.let { mp ->
            try {
                mp.unregisterCallback(projectionCallback)
                mp.stop()
            } catch (_: Throwable) {
            }
        }
        projection = null
        capture?.post {
            try {
                reader?.close()
            } catch (_: Throwable) {
            }
            reader = null
        }
        captureThread?.quitSafely()
        captureThread = null
        capture = null
        python.execute {
            coach?.close()
            coach = null
        }
        python.shutdown()
        try {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } catch (_: Throwable) {
        }
        stopSelf()
    }

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            main.post { shutdown() }                                // the user stopped sharing, or the screen locked
        }

        override fun onCapturedContentResize(width: Int, height: Int) {
            capture?.post { resizeCapture(width, height) }
        }

        override fun onCapturedContentVisibilityChanged(isVisible: Boolean) {
            contentVisible = isVisible
            main.post { overlay?.view?.contentVisible = isVisible }
        }
    }

    /** "Share one app": follow the shared app's size (capture thread). */
    private fun resizeCapture(w: Int, h: Int) {
        if (w <= 0 || h <= 0 || (w == captureW && h == captureH)) return
        val vd = virtualDisplay ?: return
        try {
            val r = ImageReader.newInstance(w, h, PixelFormat.RGBA_8888, 2)
            vd.resize(w, h, resources.displayMetrics.densityDpi)
            vd.surface = r.surface
            reader?.close()
            reader = r
            captureW = w
            captureH = h
            main.post { overlay?.view?.frameAspect = w.toFloat() / h }
        } catch (t: Throwable) {
            Log.w(TAG, "capture resize to ${w}x$h failed", t)
        }
    }

    // ------------------------------------------------------------------------------ Python
    private fun startPython() {
        try {
            val pc = PythonCoach(applicationContext)
            val s = prefs.settings()
            pc.start(s)
            coach = pc
            activeSettings = s
            pythonReady = true
            main.post {
                overlay?.view?.localStatus = null
                overlay?.view?.showMessage("코치 준비 완료! 루미큐브 화면으로 가세요")
                updateNotification("루미큐브 화면을 읽고 있어요")
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Python coach did not start", t)
            main.post {
                overlay?.view?.localStatus = "코치를 시작하지 못했어요"
                overlay?.view?.showMessage("오류: ${t.message?.take(200) ?: t.javaClass.simpleName}", 20000L,
                    OverlayView.COLOR_HINT_BG)
                updateNotification("코치를 시작하지 못했어요")
            }
        }
    }

    private fun applySettings() {
        val s = prefs.settings()
        if (stopped || python.isShutdown) return
        python.execute {
            val pc = coach ?: return@execute
            try {
                val old = activeSettings
                if (old == null || old.players != s.players || old.turnSeconds != s.turnSeconds) {
                    pc.start(s)                                     // new game settings: a fresh coach
                } else {
                    if (old.melded != s.melded) pc.setMelded(s.melded)
                    if (old.debug != s.debug) pc.setDebug(s.debug)
                }
                activeSettings = s
            } catch (t: Throwable) {
                Log.w(TAG, "settings not applied", t)
            }
        }
    }

    // ------------------------------------------------------------------------------ frames
    private val tick = object : Runnable {
        override fun run() {
            if (stopped) return
            var delay = TICK_MS
            try {
                delay = captureOnce()
            } catch (t: Throwable) {
                Log.w(TAG, "frame skipped", t)
            }
            capture?.postDelayed(this, delay)
        }
    }

    /** Grabs the newest frame and hands it to Python (capture thread). Returns the delay until the next try. */
    private fun captureOnce(): Long {
        val r = reader ?: return TICK_MS
        if (busy.get()) return BUSY_RETRY_MS                     // Python is still on the previous frame
        if (!contentVisible) {
            r.acquireLatestImage()?.close()                         // keep the queue drained
            return TICK_MS
        }
        val next = if (blink) BLINK_TICK_MS else TICK_MS
        val blinkNow = blink && pythonReady && !guidanceHidden
        if (blinkNow) {
            r.acquireLatestImage()?.close()                         // frames from before the hide show our drawings
            onMainAndWait { overlay?.setDrawingVisible(false) }
            SystemClock.sleep(BLINK_WAIT_MS)                        // let a frame without our drawings arrive
        }
        val image = try {
            r.acquireLatestImage()
        } finally {
            if (blinkNow) main.post { overlay?.setDrawingVisible(true) }
        }
        if (image == null) {
            // Nothing changed on screen. Show the coach the last frame again now and then, so that
            // its clock (a turn that started, a tile that settled) keeps moving.
            val last = lastFrame
            if (last != null && SystemClock.elapsedRealtime() - lastFedAt >= REFEED_MS) feed(last)
            return next
        }

        val frame: RgbFrame
        var probeSeen = false
        try {
            val plane = image.planes[0]
            val buf = plane.buffer
            val need = buf.remaining()
            var bytes = raw
            if (bytes == null || bytes.size < need) {
                bytes = ByteArray(need)
                raw = bytes
            }
            buf.get(bytes, 0, need)
            val rowStride = plane.rowStride
            val pixelStride = plane.pixelStride
            val px = probeX
            val py = probeY
            if (px < image.width && py < image.height) {
                probeSeen = Frames.isProbe(bytes, px, py, rowStride, pixelStride)
            }
            frame = Frames.rgbaToRgb(bytes, image.width, image.height, rowStride, pixelStride,
                Frames.factorFor(image.width))
        } finally {
            image.close()
        }

        // Is our own drawing in the capture? Only judge while the probe is up and the screen is
        // landscape (the game; the capture then matches the screen pixel for pixel).
        if (leak.deciding && probeOn && overlayLandscape) {
            leak.observe(probeSeen)?.let { verdict -> main.post { onLeakVerdict(verdict) } }
        }
        lastFrame = frame
        feed(frame)
        return next
    }

    /** Hands [frame] to Python, unless it is not running yet (capture thread). */
    private fun feed(frame: RgbFrame) {
        if (!pythonReady) return
        val pc = coach ?: return
        busy.set(true)
        val t = SystemClock.elapsedRealtime()
        lastFedAt = t
        main.postDelayed(slowCheck, SLOW_MS)
        try {
            python.execute {
                try {
                    val parsed = CoachFrame.parse(pc.feed(frame, t / 1000.0))
                    main.post { onFrame(parsed) }
                } catch (e: Throwable) {
                    Log.w(TAG, "coach failed on a frame", e)
                    main.post { onFrameError(e) }
                } finally {
                    busy.set(false)
                    main.removeCallbacks(slowCheck)
                }
            }
        } catch (e: Throwable) {                                    // executor already shut down
            busy.set(false)
            main.removeCallbacks(slowCheck)
        }
    }

    private val slowCheck = Runnable {
        if (busy.get()) overlay?.view?.localStatus = SLOW_STATUS
    }

    private fun onFrame(f: CoachFrame) {
        val v = overlay?.view ?: return
        if (v.localStatus == SLOW_STATUS) v.localStatus = null
        v.update(f)
        if (f.state != lastState) {
            lastState = f.state
            updateNotification(
                when (f.state) {
                    CoachFrame.GUIDING -> "내 차례: 안내 중"
                    CoachFrame.DRAW -> "내 차례: 먹기 추천"
                    CoachFrame.DONE -> "내 차례: ✓ 누르기"
                    CoachFrame.MY_TURN -> "내 차례"
                    else -> "루미큐브 화면을 읽고 있어요"
                },
            )
        }
    }

    private fun onFrameError(e: Throwable) {
        val v = overlay?.view ?: return
        if (v.localStatus == SLOW_STATUS) v.localStatus = null
        val now = SystemClock.elapsedRealtime()
        if (now - lastErrorAt > 10_000L) {                          // at most one error banner every 10 s
            lastErrorAt = now
            v.showMessage("코치 오류: ${e.message?.lineSequence()?.lastOrNull { it.isNotBlank() }?.take(160) ?: e.javaClass.simpleName}",
                5000L, OverlayView.COLOR_HINT_BG)
        }
    }

    private fun onLeakVerdict(leaking: Boolean) {
        probeOn = false
        overlay?.view?.showProbe = false
        if (leaking) {
            blink = true
            overlay?.view?.showMessage("전체 화면 공유 중이라 표시가 깜빡여요. 다음엔 '앱 한 개'를 고르세요",
                9000L, OverlayView.COLOR_HINT_BG)
        }
    }

    private fun toggleGuidance() {
        guidanceHidden = !guidanceHidden
        overlay?.view?.guidanceHidden = guidanceHidden
        overlay?.setBubbleHiddenState(guidanceHidden)
        updateNotification(if (guidanceHidden) "표시를 숨겼어요" else "루미큐브 화면을 읽고 있어요")
    }

    private fun onMainAndWait(block: () -> Unit) {
        val latch = CountDownLatch(1)
        main.post {
            try {
                block()
            } finally {
                latch.countDown()
            }
        }
        latch.await(300, TimeUnit.MILLISECONDS)
    }

    @Suppress("DEPRECATION")
    private fun landscapeSize(): Pair<Int, Int> {
        val p = Point()
        try {
            getSystemService(DisplayManager::class.java).getDisplay(Display.DEFAULT_DISPLAY)?.getRealSize(p)
        } catch (_: Throwable) {
        }
        val w = max(p.x, p.y)
        val h = min(p.x, p.y)
        return if (w > 0 && h > 0) w to h else 2340 to 1080
    }

    // ------------------------------------------------------------------------------ notification
    private fun startInForeground() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "코치 실행 중", NotificationManager.IMPORTANCE_LOW).apply {
                description = "루미큐브 코치가 화면을 읽는 동안 표시돼요"
                setShowBadge(false)
            },
        )
        val n = notification(notificationText)
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIFICATION_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        } else {
            startForeground(NOTIFICATION_ID, n)
        }
    }

    private fun updateNotification(text: String) {
        if (stopped) return
        notificationText = text
        try {
            getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, notification(text))
        } catch (_: Throwable) {
        }
    }

    private fun notification(text: String): Notification {
        val flags = PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), flags)
        val stop = PendingIntent.getService(this, 1, Intent(this, CoachService::class.java).setAction(ACTION_STOP), flags)
        val toggle = PendingIntent.getService(this, 2, Intent(this, CoachService::class.java).setAction(ACTION_TOGGLE), flags)
        val noIcon: Icon? = null
        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_coach)
            .setContentTitle("루미큐브 코치")
            .setContentText(text)
            .setContentIntent(open)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .addAction(Notification.Action.Builder(noIcon, if (guidanceHidden) "표시 보이기" else "표시 숨기기", toggle).build())
            .addAction(Notification.Action.Builder(noIcon, "중지", stop).build())
            .build()
    }

    companion object {
        private const val TAG = "RummikubCoach"
        const val ACTION_START = "io.github.ngh3651.rummikubcoach.START"
        const val ACTION_STOP = "io.github.ngh3651.rummikubcoach.STOP"
        const val ACTION_TOGGLE = "io.github.ngh3651.rummikubcoach.TOGGLE"
        const val ACTION_SETTINGS = "io.github.ngh3651.rummikubcoach.SETTINGS"
        private const val EXTRA_RESULT_CODE = "result_code"
        private const val EXTRA_DATA = "data"
        private const val CHANNEL_ID = "coach"
        private const val NOTIFICATION_ID = 1

        private const val TICK_MS = 350L
        private const val BUSY_RETRY_MS = 60L
        private const val BLINK_TICK_MS = 750L
        private const val BLINK_WAIT_MS = 130L
        private const val SLOW_MS = 400L
        /** Feed the last frame again after this long without a new one (static screen). */
        private const val REFEED_MS = 1000L
        private const val SLOW_STATUS = "분석 중…"
        /** A pixel inside the probe square (overlay coordinates = captured coordinates when the whole screen is shared). */
        private const val PROBE_SAMPLE = 3

        /** True while a coaching session is up (for the main screen). */
        @Volatile
        var running = false
            private set

        fun start(context: Context, resultCode: Int, data: Intent) {
            val i = Intent(context, CoachService::class.java)
                .setAction(ACTION_START)
                .putExtra(EXTRA_RESULT_CODE, resultCode)
                .putExtra(EXTRA_DATA, data)
            context.startForegroundService(i)
        }

        fun stop(context: Context) {
            if (running) context.startService(Intent(context, CoachService::class.java).setAction(ACTION_STOP))
        }

        /** The player changed a setting on the main screen. */
        fun settingsChanged(context: Context) {
            if (running) context.startService(Intent(context, CoachService::class.java).setAction(ACTION_SETTINGS))
        }
    }
}
