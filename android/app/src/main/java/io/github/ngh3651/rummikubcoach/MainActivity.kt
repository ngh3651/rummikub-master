package io.github.ngh3651.rummikubcoach

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.util.TypedValue
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import kotlin.math.roundToInt

/**
 * The app's only screen: permissions, the game settings, start / stop, and how to read the
 * guidance. Built in code (no XML layouts, no AndroidX).
 */
class MainActivity : Activity() {
    private lateinit var prefs: Prefs
    private val handler = Handler(Looper.getMainLooper())

    private lateinit var overlayStatus: TextView
    private lateinit var overlayButton: Button
    private var notifyStatus: TextView? = null
    private var notifyButton: Button? = null
    private lateinit var runStatus: TextView
    private lateinit var startButton: Button
    private lateinit var stopButton: Button
    private var notificationsAskedAt = 0L

    private val refresh = object : Runnable {
        override fun run() {
            updateState()
            handler.postDelayed(this, 1000L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = Prefs(this)
        setContentView(buildUi())
        edgeToEdge()
    }

    override fun onResume() {
        super.onResume()
        handler.post(refresh)
    }

    override fun onPause() {
        handler.removeCallbacks(refresh)
        super.onPause()
    }

    // ------------------------------------------------------------------------------ actions
    private fun startCoach() {
        if (CoachService.running) {
            toast("이미 켜져 있어요. 루미큐브 화면으로 가세요")
            return
        }
        if (!Settings.canDrawOverlays(this)) {
            toast("먼저 '다른 앱 위에 표시'를 허용해 주세요")
            openOverlaySettings()
            return
        }
        try {
            val mpm = getSystemService(MediaProjectionManager::class.java)
            // Android 14 QPR2+ asks "앱 한 개" or "전체 화면"; the coach works with both
            startActivityForResult(mpm.createScreenCaptureIntent(), REQ_CAPTURE)
        } catch (t: Throwable) {
            toast("화면 공유를 시작할 수 없어요: ${t.message ?: t.javaClass.simpleName}")
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQ_CAPTURE) return
        if (resultCode == RESULT_OK && data != null) {
            try {
                CoachService.start(this, resultCode, data)
                toast("코치를 켰어요. 루미큐브 화면으로 가세요")
            } catch (t: Throwable) {
                toast("코치를 켜지 못했어요: ${t.message ?: t.javaClass.simpleName}")
            }
        } else {
            toast("화면 공유를 취소했어요")
        }
        handler.postDelayed({ updateState() }, 600L)
    }

    private fun stopCoach() {
        CoachService.stop(this)
        handler.postDelayed({ updateState() }, 400L)
    }

    private fun openOverlaySettings() {
        try {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
        } catch (_: Throwable) {
            try {
                startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION))
            } catch (_: Throwable) {
                toast("설정 › 애플리케이션 › 루미큐브 코치에서 '다른 앱 위에 표시'를 켜 주세요")
            }
        }
    }

    private fun askNotifications() {
        if (Build.VERSION.SDK_INT < 33) return
        notificationsAskedAt = SystemClock.uptimeMillis()
        requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), REQ_NOTIFICATIONS)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_NOTIFICATIONS) return
        val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
        // answered at once = no dialog was shown (denied before): open the app's notification settings
        if (!granted && SystemClock.uptimeMillis() - notificationsAskedAt < 400L) {
            try {
                startActivity(
                    Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, packageName),
                )
            } catch (_: Throwable) {
            }
        }
        updateState()
    }

    private fun settingsChanged() {
        CoachService.settingsChanged(this)
    }

    private fun notificationsAllowed(): Boolean =
        Build.VERSION.SDK_INT < 33 ||
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED

    private fun updateState() {
        val overlayOk = Settings.canDrawOverlays(this)
        overlayStatus.text = if (overlayOk) "✓ 다른 앱 위에 표시: 허용됨" else "✗ 다른 앱 위에 표시: 허용이 필요해요"
        overlayStatus.setTextColor(if (overlayOk) OK_GREEN else BAD_RED)
        overlayButton.visibility = if (overlayOk) View.GONE else View.VISIBLE

        notifyStatus?.let { s ->
            val ok = notificationsAllowed()
            s.text = if (ok) "✓ 알림: 허용됨" else "△ 알림: 꺼져 있어요 (없어도 되지만, 알림에서 바로 중지할 수 있어요)"
            s.setTextColor(if (ok) OK_GREEN else WARN_ORANGE)
            notifyButton?.visibility = if (ok) View.GONE else View.VISIBLE
        }

        val running = CoachService.running
        runStatus.text = if (running) "● 코치가 켜져 있어요" else "○ 코치가 꺼져 있어요"
        runStatus.setTextColor(if (running) OK_GREEN else TEXT_DIM)
        startButton.isEnabled = !running
        stopButton.isEnabled = running
    }

    // ------------------------------------------------------------------------------ layout
    private fun buildUi(): View {
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(20), dp(20), dp(36))
        }
        col += text("루미큐브 코치", 26f, bold = true, color = ACCENT)
        col += text("공식 루미큐브 앱 위에 '어느 타일을 어디로 옮길지'를 빛나는 테두리와 화살표로 보여줘요. " +
            "휴대폰만 있으면 돼요.", 15f)
        col += text("버전 ${versionName()}", 12f, color = TEXT_DIM)

        col += heading("1. 권한")
        overlayStatus = text("", 15f, bold = true)
        col += overlayStatus
        overlayButton = button("'다른 앱 위에 표시' 허용하러 가기") { openOverlaySettings() }
        col += overlayButton
        if (Build.VERSION.SDK_INT >= 33) {
            val s = text("", 14f)
            notifyStatus = s
            col += s
            val b = button("알림 허용하기") { askNotifications() }
            notifyButton = b
            col += b
        }
        col += text("설정의 스위치가 회색으로 막혀 켜지지 않으면: 설정 › 애플리케이션 › 루미큐브 코치 › " +
            "오른쪽 위 ⋮ › '제한된 설정 허용'을 누른 뒤 다시 켜 주세요.", 13f, color = TEXT_DIM)

        col += heading("2. 게임 설정")
        col += text("인원", 15f, bold = true)
        col += radioRow(listOf(2 to "2명", 3 to "3명", 4 to "4명"), prefs.players) {
            prefs.players = it
            settingsChanged()
        }
        col += text("3·4인 게임은 아직 충분히 확인하지 못했어요.", 13f, color = TEXT_DIM)
        col += text("턴 시간", 15f, bold = true)
        col += radioRow(listOf(30 to "30초", 60 to "60초", 90 to "90초", 120 to "120초"), prefs.turnSeconds) {
            prefs.turnSeconds = it
            settingsChanged()
        }
        col += checkBox("이미 30점 등록을 했어요", prefs.melded) {
            prefs.melded = it
            settingsChanged()
        }
        col += text("게임 중간에 코치를 켰는데 첫 등록(30점)을 이미 마쳤다면 체크하세요.", 13f, color = TEXT_DIM)
        col += checkBox("인식한 타일 표시 (확인용)", prefs.debug) {
            prefs.debug = it
            settingsChanged()
        }
        col += text("표시가 게임과 어긋나 보일 때 켜 보세요. 코치가 읽은 타일마다 초록 테두리와 이름이 나와요.",
            13f, color = TEXT_DIM)

        col += heading("3. 시작")
        runStatus = text("", 15f, bold = true)
        col += runStatus
        startButton = button("코치 시작", big = true) { startCoach() }
        col += startButton
        stopButton = button("코치 중지") { stopCoach() }
        col += stopButton
        col += text("화면 공유 창이 뜨면 '앱 한 개'(단일 앱)를 고르고 루미큐브를 선택하세요. " +
            "'전체 화면'을 골라도 되지만 그때는 표시가 가끔 깜빡여요.", 15f)
        col += text("처음 시작할 때는 준비에 30초쯤 걸려요. 화면 위쪽 가운데의 작은 글씨가 지금 상태예요.",
            13f, color = TEXT_DIM)

        col += heading("화면 보는 법")
        col += bullet("노랗게 빛나는 테두리: 지금 집을 타일")
        col += bullet("하늘색 점선 칸: 그 타일을 놓을 곳 (\"빈 곳 아무 데나\"가 보이면 그 근처 빈 곳 어디든)")
        col += bullet("노란 화살표와 움직이는 그림자: 이렇게 끌어서 옮기세요")
        col += bullet("+ 버튼의 주황 테두리: 낼 게 없으니 한 장 먹으세요")
        col += bullet("✓ 버튼의 초록 테두리: 다 놓았으니 눌러서 차례를 끝내세요")
        col += bullet("떠 있는 동그란 버튼: 누르면 표시 숨기기/보이기, 끌면 자리 옮기기, 길게 누르면 코치 중지")
        col += bullet("알림의 '중지'로도 언제든 끌 수 있어요")

        col += heading("공정하게 쓰기")
        col += text("다른 사람과 하는 대전에서 코치를 쓰면 상대에게 공정하지 않아요. " +
            "연습 게임, 컴퓨터 상대, 끝난 판 복기에 써 주세요.", 15f)

        return ScrollView(this).apply {
            setBackgroundColor(Color.WHITE)
            isFillViewport = true
            addView(col)
        }
    }

    /** Draw behind the system bars (enforced from Android 15 on) and pad the content by their size. */
    private fun edgeToEdge() {
        if (Build.VERSION.SDK_INT < 30) return
        val content = findViewById<View>(android.R.id.content) ?: return
        @Suppress("DEPRECATION")                                   // a no-op from Android 15 on (always edge-to-edge)
        window.setDecorFitsSystemWindows(false)
        @Suppress("DEPRECATION")
        window.statusBarColor = Color.TRANSPARENT
        @Suppress("DEPRECATION")
        window.navigationBarColor = Color.TRANSPARENT
        val light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
            WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
        window.insetsController?.setSystemBarsAppearance(light, light)
        content.setBackgroundColor(Color.WHITE)
        content.setOnApplyWindowInsetsListener { v, insets ->
            val i = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            v.setPadding(i.left, i.top, i.right, i.bottom)
            WindowInsets.CONSUMED
        }
        content.requestApplyInsets()
    }

    private fun heading(s: String): TextView = text(s, 19f, bold = true, color = ACCENT).apply {
        setPadding(0, dp(22), 0, dp(4))
    }

    private fun bullet(s: String): TextView = text("•  $s", 15f)

    private fun text(s: String, sp: Float, bold: Boolean = false, color: Int = TEXT): TextView =
        TextView(this).apply {
            text = s
            setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
            setTextColor(color)
            setLineSpacing(0f, 1.15f)
            if (bold) typeface = Typeface.DEFAULT_BOLD
            setPadding(0, dp(3), 0, dp(3))
        }

    private fun button(label: String, big: Boolean = false, onClick: () -> Unit): Button =
        Button(this).apply {
            text = label
            isAllCaps = false
            setTextSize(TypedValue.COMPLEX_UNIT_SP, if (big) 20f else 15f)
            if (big) {
                backgroundTintList = ColorStateList(
                    arrayOf(intArrayOf(-android.R.attr.state_enabled), intArrayOf()),
                    intArrayOf(Color.rgb(189, 189, 189), ACCENT),
                )
                setTextColor(Color.WHITE)
                minHeight = dp(64)
            }
            setOnClickListener { onClick() }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(6) }
        }

    private fun checkBox(label: String, checked: Boolean, onChange: (Boolean) -> Unit): CheckBox =
        CheckBox(this).apply {
            text = label
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
            setTextColor(TEXT)
            isChecked = checked
            setPadding(paddingLeft, dp(8), paddingRight, dp(8))
            setOnCheckedChangeListener { _, on -> onChange(on) }
        }

    private fun radioRow(options: List<Pair<Int, String>>, selected: Int, onChange: (Int) -> Unit): RadioGroup {
        val group = RadioGroup(this).apply { orientation = RadioGroup.HORIZONTAL }
        val ids = HashMap<Int, Int>()
        for ((value, label) in options) {
            val b = RadioButton(this).apply {
                id = View.generateViewId()
                text = label
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
                setTextColor(TEXT)
                setPadding(paddingLeft, dp(6), dp(14), dp(6))
            }
            ids[b.id] = value
            group.addView(b)
            if (value == selected) group.check(b.id)
        }
        group.setOnCheckedChangeListener { _, id -> ids[id]?.let(onChange) }
        return group
    }

    @Suppress("DEPRECATION")
    private fun versionName(): String = try {
        packageManager.getPackageInfo(packageName, 0).versionName ?: "?"
    } catch (_: Throwable) {
        "?"
    }

    private fun toast(s: String) = Toast.makeText(this, s, Toast.LENGTH_LONG).show()

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).roundToInt()

    private operator fun LinearLayout.plusAssign(v: View) = addView(v)

    companion object {
        private const val REQ_CAPTURE = 1
        private const val REQ_NOTIFICATIONS = 2

        private val ACCENT = Color.rgb(27, 63, 143)
        private val TEXT = Color.rgb(33, 33, 33)
        private val TEXT_DIM = Color.rgb(97, 97, 97)
        private val OK_GREEN = Color.rgb(46, 125, 50)
        private val BAD_RED = Color.rgb(198, 40, 40)
        private val WARN_ORANGE = Color.rgb(230, 81, 0)
    }
}
