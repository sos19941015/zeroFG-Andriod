package com.lsfg.android.session

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.hardware.input.InputManager
import android.os.Build
import android.provider.Settings
import android.util.DisplayMetrics
import android.view.WindowManager
import androidx.core.content.FileProvider
import com.lsfg.android.prefs.LsfgPreferences
import rikka.shizuku.Shizuku
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Builds comprehensive, shareable diagnostic reports containing device/OS info,
 * permission & AccessibilityService health, current ZeroFG settings, a live
 * Vulkan capability probe, any recent crash report, and the tail of `lsfg.log`.
 */
object DiagnosticsExporter {

    private const val DIAGNOSTICS_FILE = "zerofg_diagnostics.txt"

    data class VulkanCheckResult(
        val supported: Boolean,
        val gpuName: String,
        val effectiveApi: String,
        val deviceApi: String,
        val failureReason: String,
        val rawReport: String,
    )

    @Volatile
    private var cachedVulkan: VulkanCheckResult? = null

    fun probeVulkan(forceRefresh: Boolean = false): VulkanCheckResult {
        if (!forceRefresh) {
            cachedVulkan?.let { return it }
        }
        val raw = runCatching { NativeBridge.probeVulkanDiagnostics() }
            .getOrElse { e ->
                "supported=0\ngpu=unknown\napi_effective=0.0.0\napi_device=0.0.0\nfailure_reason=JNI probe failed: ${e.message ?: e.javaClass.simpleName}"
            }
        val parsed = parseVulkanReport(raw)
        cachedVulkan = parsed
        return parsed
    }

    private fun parseVulkanReport(raw: String): VulkanCheckResult {
        val map = LinkedHashMap<String, String>()
        for (line in raw.lineSequence()) {
            val idx = line.indexOf('=')
            if (idx > 0) {
                val key = line.substring(0, idx).trim()
                val value = line.substring(idx + 1).trim()
                map[key] = value
            }
        }
        val supported = map["supported"] == "1"
        val gpuName = map["gpu"].orEmpty().ifBlank { "unknown" }
        val effectiveApi = map["api_effective"].orEmpty().ifBlank { "0.0.0" }
        val deviceApi = map["api_device"].orEmpty().ifBlank { effectiveApi }
        val rawReason = map["failure_reason"].orEmpty()
        val failureReason = if (rawReason.isBlank() || rawReason == "none") "" else rawReason
        return VulkanCheckResult(
            supported = supported,
            gpuName = gpuName,
            effectiveApi = effectiveApi,
            deviceApi = deviceApi,
            failureReason = failureReason,
            rawReport = raw.trimEnd(),
        )
    }

    fun buildReportText(ctx: Context, maxLogBytes: Int = 128 * 1024): String {
        val prefs = LsfgPreferences(ctx)
        val cfg = prefs.load()
        val vk = probeVulkan()
        val pkgInfo = runCatching { ctx.packageManager.getPackageInfo(ctx.packageName, 0) }.getOrNull()
        val versionName = pkgInfo?.versionName ?: "unknown"
        val versionCode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            pkgInfo?.longVersionCode ?: -1L
        } else {
            @Suppress("DEPRECATION")
            (pkgInfo?.versionCode?.toLong() ?: -1L)
        }
        val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss Z", Locale.US).format(Date())

        val wm = ctx.getSystemService(Context.WINDOW_SERVICE) as? WindowManager
        val displaySummary = runCatching {
            if (wm == null) {
                "unavailable"
            } else {
                val (w, h) = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    val b = wm.maximumWindowMetrics.bounds
                    b.width() to b.height()
                } else {
                    val dm = DisplayMetrics()
                    @Suppress("DEPRECATION")
                    wm.defaultDisplay.getRealMetrics(dm)
                    dm.widthPixels to dm.heightPixels
                }
                @Suppress("DEPRECATION")
                val hz = wm.defaultDisplay?.refreshRate ?: 0f
                "${w}x${h} @ ${"%.1f".format(Locale.US, hz)}Hz"
            }
        }.getOrDefault("unavailable")

        val canDrawOverlays = runCatching { Settings.canDrawOverlays(ctx) }.getOrDefault(false)
        val a11yEnabled = runCatching { PermissionsHelper.isAccessibilityServiceEnabled(ctx) }.getOrDefault(false)
        val a11yConnected = LsfgAccessibilityService.instance != null
        val a11yHealth = when {
            cfg.trustedOverlay && !a11yConnected ->
                "WARNING: trustedOverlay enabled in prefs but AccessibilityService is NOT connected (may be killed by OEM battery optimization)"
            !cfg.trustedOverlay ->
                "WARNING: trustedOverlay OFF (Android 12+ may block touch passthrough or force 0.8 alpha)"
            else ->
                "OK (TYPE_ACCESSIBILITY_OVERLAY)"
        }
        val maxOpacity = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            runCatching {
                ctx.getSystemService(InputManager::class.java)?.maximumObscuringOpacityForTouch
            }.getOrNull()?.toString() ?: "unknown"
        } else {
            "n/a (API < 31)"
        }
        val shizukuReady = runCatching {
            Shizuku.pingBinder() &&
                Shizuku.checkSelfPermission() == android.content.pm.PackageManager.PERMISSION_GRANTED
        }.getOrDefault(false)

        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}"
        } else {
            "n/a"
        }

        val lastCrash = runCatching { CrashReporter.readCrashSummary(ctx, 16 * 1024) }.getOrDefault("")
        val logTail = readLogTail(CrashReporter.logFile(ctx), maxLogBytes)

        return buildString {
            appendLine("=== ZeroFG Android Diagnostic Report ===")
            appendLine("time: $ts")
            appendLine("package: ${ctx.packageName}")
            appendLine("version: $versionName ($versionCode)")
            appendLine()

            appendLine("--- Device & OS ---")
            appendLine("manufacturer: ${Build.MANUFACTURER}")
            appendLine("brand: ${Build.BRAND}")
            appendLine("model: ${Build.MODEL}")
            appendLine("product: ${Build.PRODUCT}")
            appendLine("hardware: ${Build.HARDWARE}")
            appendLine("board: ${Build.BOARD}")
            appendLine("soc: $soc")
            appendLine("android: ${Build.VERSION.RELEASE} (sdk ${Build.VERSION.SDK_INT})")
            appendLine("buildDisplay: ${Build.DISPLAY}")
            appendLine("abis: ${Build.SUPPORTED_ABIS.joinToString(",")}")
            appendLine("display: $displaySummary")
            appendLine()

            appendLine("--- Permissions & Overlay Health ---")
            appendLine("canDrawOverlays: $canDrawOverlays")
            appendLine("trustedOverlayPref: ${cfg.trustedOverlay}")
            appendLine("accessibilitySettingEnabled: $a11yEnabled")
            appendLine("accessibilityServiceConnected: $a11yConnected")
            appendLine("accessibilityHealth: $a11yHealth")
            appendLine("maxObscuringOpacityForTouch: $maxOpacity")
            appendLine("shizukuReady: $shizukuReady")
            appendLine()

            appendLine("--- Current Settings ---")
            appendLine("lsfgEnabled: ${cfg.lsfgEnabled}")
            appendLine("multiplier: ${cfg.multiplier}")
            appendLine("animeMode: ${cfg.animeMode}")
            appendLine("captureSource: ${cfg.captureSource.name}")
            appendLine("targetPackage: ${cfg.targetPackage ?: "(none)"}")
            appendLine("overlayMode: ${cfg.overlayMode.name}")
            appendLine("drawerEdge: ${cfg.drawerEdge.name}")
            appendLine("fpsCounterEnabled: ${cfg.fpsCounterEnabled}")
            appendLine("frameGraphEnabled: ${cfg.frameGraphEnabled}")
            appendLine("gpuPostProcessingEnabled: ${cfg.gpuPostProcessingEnabled}")
            appendLine("gpuPostProcessingMethod: ${cfg.gpuPostProcessingMethod.name}")
            appendLine("pacingPreset: ${cfg.pacingPreset.name}")
            appendLine("vsyncAlignmentEnabled: ${cfg.vsyncAlignmentEnabled}")
            appendLine("targetFpsCap: ${cfg.targetFpsCap}")
            appendLine()

            appendLine("--- Vulkan Hardware Probe ---")
            appendLine(vk.rawReport)
            appendLine()

            appendLine("--- Last Crash (if any) ---")
            if (lastCrash.isBlank()) {
                appendLine("(none)")
            } else {
                appendLine(lastCrash.trimEnd())
            }
            appendLine()

            appendLine("--- Recent Runtime Log (tail) ---")
            if (logTail.isBlank()) {
                appendLine("(empty)")
            } else {
                appendLine(logTail.trimEnd())
            }
        }
    }

    private fun readLogTail(file: File, maxBytes: Int): String {
        if (!file.exists() || file.length() == 0L) return ""
        return runCatching {
            val all = file.readBytes()
            if (all.size <= maxBytes) {
                String(all, Charsets.UTF_8)
            } else {
                var start = all.size - maxBytes
                // Advance to next newline so we don't split the first line mid-UTF8/mid-text.
                while (start < all.size && all[start] != '\n'.code.toByte()) {
                    start++
                }
                if (start < all.size) start++
                String(all, start, all.size - start, Charsets.UTF_8)
            }
        }.getOrDefault("")
    }

    fun buildShareIntent(ctx: Context): Intent {
        val report = buildReportText(ctx, 128 * 1024)
        val outFile = File(ctx.filesDir, DIAGNOSTICS_FILE)
        outFile.writeText(report, Charsets.UTF_8)

        val authority = "${ctx.packageName}.fileprovider"
        val uri = FileProvider.getUriForFile(ctx, authority, outFile)
        val subject = "ZeroFG Android diagnostics — ${Build.MANUFACTURER} ${Build.MODEL}"

        return Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, subject)
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
    }

    fun copySummaryToClipboard(ctx: Context) {
        val summary = buildReportText(ctx, 16 * 1024)
        val cm = ctx.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
        cm.setPrimaryClip(ClipData.newPlainText("ZeroFG Diagnostics", summary))
    }

    fun clearLogs(ctx: Context) {
        // Truncate lsfg.log in-place so the open native O_APPEND fd keeps
        // writing cleanly from offset 0 instead of writing to an unlinked inode.
        val logFile = CrashReporter.logFile(ctx)
        if (logFile.exists()) {
            runCatching { FileOutputStream(logFile, false).close() }
        }
        runCatching { CrashReporter.crashFile(ctx).delete() }
        runCatching { CrashReporter.seenCrashFile(ctx).delete() }
        runCatching { File(ctx.filesDir, DIAGNOSTICS_FILE).delete() }
    }
}
