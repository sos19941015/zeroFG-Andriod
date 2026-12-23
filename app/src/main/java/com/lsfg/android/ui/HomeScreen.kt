package com.lsfg.android.ui

import android.content.Context
import android.content.Intent
import android.media.projection.MediaProjectionConfig
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Accessibility
import androidx.compose.material.icons.filled.BugReport
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.Gavel
import androidx.compose.material.icons.filled.School
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.navigation.NavHostController
import com.lsfg.android.R
import com.lsfg.android.SHOW_IMAGE_QUALITY
import com.lsfg.android.prefs.CaptureSource
import com.lsfg.android.prefs.LsfgPreferences
import com.lsfg.android.session.CrashReporter
import com.lsfg.android.session.DiagnosticsExporter
import com.lsfg.android.session.LsfgAccessibilityService
import com.lsfg.android.session.LsfgForegroundService
import com.lsfg.android.session.PermissionsHelper
import com.lsfg.android.session.ShizukuCaptureEngine
import com.lsfg.android.ui.components.IconBadge
import com.lsfg.android.ui.components.LsfgCard
import com.lsfg.android.ui.components.LsfgLogoMark
import com.lsfg.android.ui.components.LsfgSecondaryButton
import com.lsfg.android.ui.components.SessionCTA
import com.lsfg.android.ui.components.StatusTone
import com.lsfg.android.ui.components.StepCard
import com.lsfg.android.ui.theme.LsfgPrimary
import com.lsfg.android.ui.theme.LsfgStatusGood
import com.lsfg.android.ui.theme.LsfgStatusWarn
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import rikka.shizuku.Shizuku

@Composable
fun HomeScreen(nav: NavHostController) {
    val ctx = LocalContext.current
    val prefs = remember { LsfgPreferences(ctx) }
    val state by produceConfigState(prefs).collectAsState()

    var lastError by remember { mutableStateOf<String?>(null) }
    var pendingTargetPkg by remember { mutableStateOf<String?>(null) }
    var pendingCaptureSource by remember { mutableStateOf(CaptureSource.MEDIA_PROJECTION) }
    var showCrashDialog by remember { mutableStateOf(false) }
    var crashPreview by remember { mutableStateOf("") }
    var showCrashDetail by remember { mutableStateOf(false) }
    var shizukuPermissionRetry by remember { mutableStateOf<(() -> Unit)?>(null) }
    var showTutorialPrompt by remember { mutableStateOf(false) }
    var vulkanCheck by remember { mutableStateOf<DiagnosticsExporter.VulkanCheckResult?>(null) }
    var showUnsupportedDialog by remember { mutableStateOf(false) }

    LaunchedEffect(Unit) {
        if (!prefs.isTutorialPromptShown()) {
            showTutorialPrompt = true
        }
        vulkanCheck = withContext(Dispatchers.IO) { DiagnosticsExporter.probeVulkan() }
        if (CrashReporter.hasPendingCrash(ctx)) {
            crashPreview = CrashReporter.readCrashSummary(ctx)
            // Move the crash file aside immediately so the dialog never
            // reappears on the next launch (e.g. if the user swipes the app
            // away instead of tapping a button). The file is still kept
            // under last_crash_seen.txt so the share chip can attach it.
            CrashReporter.markPendingCrashSeen(ctx)
            showCrashDialog = true
        }
    }

    if (showCrashDialog) {
        AlertDialog(
            onDismissRequest = { showCrashDialog = false },
            icon = {
                IconBadge(
                    icon = Icons.Filled.BugReport,
                    tint = MaterialTheme.colorScheme.tertiary,
                    size = 44.dp,
                )
            },
            title = { Text(stringResource(R.string.crash_dialog_title)) },
            text = {
                Column {
                    Text(stringResource(R.string.crash_dialog_body))
                    if (showCrashDetail) {
                        Spacer(Modifier.height(8.dp))
                        Text(
                            text = crashPreview.take(4000),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    val intent = CrashReporter.buildShareIntent(ctx)
                    if (intent != null) {
                        ctx.startActivity(
                            Intent.createChooser(intent, "Share crash report")
                                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
                        )
                    }
                    CrashReporter.clearPendingCrash(ctx)
                    showCrashDialog = false
                }) { Text(stringResource(R.string.crash_dialog_share)) }
            },
            dismissButton = {
                Row {
                    TextButton(onClick = { showCrashDetail = !showCrashDetail }) {
                        Text(stringResource(R.string.crash_dialog_view))
                    }
                    TextButton(onClick = {
                        CrashReporter.clearPendingCrash(ctx)
                        showCrashDialog = false
                    }) { Text(stringResource(R.string.crash_dialog_dismiss)) }
                }
            },
        )
    }

    if (showUnsupportedDialog) {
        val vk = vulkanCheck ?: DiagnosticsExporter.probeVulkan()
        AlertDialog(
            onDismissRequest = { showUnsupportedDialog = false },
            icon = {
                IconBadge(
                    icon = Icons.Filled.Warning,
                    tint = MaterialTheme.colorScheme.error,
                    size = 44.dp,
                )
            },
            title = { Text(stringResource(R.string.vulkan_unsupported_title)) },
            text = {
                Text(
                    stringResource(
                        R.string.vulkan_unsupported_body,
                        vk.gpuName,
                        vk.effectiveApi,
                        vk.failureReason.ifBlank { "unknown" },
                    ),
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    showUnsupportedDialog = false
                    val intent = DiagnosticsExporter.buildShareIntent(ctx)
                    ctx.startActivity(
                        Intent.createChooser(intent, ctx.getString(R.string.diag_export_file))
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
                    )
                }) { Text(stringResource(R.string.diag_export_file)) }
            },
            dismissButton = {
                TextButton(onClick = { showUnsupportedDialog = false }) {
                    Text(stringResource(R.string.diag_close))
                }
            },
        )
    }

    if (showTutorialPrompt) {
        AlertDialog(
            onDismissRequest = {
                prefs.setTutorialPromptShown(true)
                showTutorialPrompt = false
            },
            icon = {
                IconBadge(
                    icon = Icons.Filled.School,
                    tint = LsfgPrimary,
                    size = 44.dp,
                )
            },
            title = { Text(stringResource(R.string.tutorial_prompt_title)) },
            text = { Text(stringResource(R.string.tutorial_prompt_body)) },
            confirmButton = {
                TextButton(onClick = {
                    prefs.setTutorialPromptShown(true)
                    showTutorialPrompt = false
                    nav.navigate(Routes.TUTORIAL)
                }) { Text(stringResource(R.string.tutorial_prompt_view)) }
            },
            dismissButton = {
                TextButton(onClick = {
                    prefs.setTutorialPromptShown(true)
                    showTutorialPrompt = false
                }) { Text(stringResource(R.string.tutorial_prompt_skip)) }
            },
        )
    }

    val mpm = remember(ctx) {
        ctx.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
    }

    val projectionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        val data = result.data
        val target = pendingTargetPkg
        val source = pendingCaptureSource
        pendingTargetPkg = null
        pendingCaptureSource = CaptureSource.MEDIA_PROJECTION
        if (result.resultCode != android.app.Activity.RESULT_OK || data == null) {
            lastError = ctx.getString(R.string.perm_capture_denied)
            return@rememberLauncherForActivityResult
        }
        val intent = LsfgForegroundService.buildStartIntent(
            ctx = ctx,
            resultCode = result.resultCode,
            resultData = data,
            targetPackage = target,
            fpsCounter = prefs.load().fpsCounterEnabled,
            captureSource = source,
        )
        ContextCompat.startForegroundService(ctx, intent)
    }

    DisposableEffect(Unit) {
        val listener = Shizuku.OnRequestPermissionResultListener { requestCode, grantResult ->
            if (requestCode == SHIZUKU_PERMISSION_REQUEST && grantResult == android.content.pm.PackageManager.PERMISSION_GRANTED) {
                shizukuPermissionRetry?.invoke()
                shizukuPermissionRetry = null
            } else if (requestCode == SHIZUKU_PERMISSION_REQUEST) {
                lastError = "Shizuku permission denied."
            }
        }
        Shizuku.addRequestPermissionResultListener(listener)
        onDispose { Shizuku.removeRequestPermissionResultListener(listener) }
    }

    val canStart = state.targetPackage != null
    val a11yEnabled = PermissionsHelper.isAccessibilityServiceEnabled(ctx)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .statusBarsPadding()
            .padding(horizontal = 20.dp)
            .padding(top = 12.dp, bottom = 32.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        // Top bar: logo + title + quick actions
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
        ) {
            LsfgLogoMark(size = 36.dp)
            Spacer(Modifier.size(12.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = stringResource(R.string.app_name),
                    style = MaterialTheme.typography.titleLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                Text(
                    text = stringResource(R.string.home_subtitle),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            IconChip(
                icon = Icons.Filled.Accessibility,
                tint = if (a11yEnabled) LsfgStatusGood else LsfgStatusWarn,
                onClick = {
                    ctx.startActivity(
                        Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
                    )
                },
            )
            Spacer(Modifier.size(8.dp))
            IconChip(
                icon = Icons.Filled.BugReport,
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                onClick = {
                    val intent = DiagnosticsExporter.buildShareIntent(ctx)
                    ctx.startActivity(
                        Intent.createChooser(intent, ctx.getString(R.string.diag_export_file))
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
                    )
                },
            )
        }

        // Hero session card with CTA
        LsfgCard(accent = true) {
            SessionCTA(
                running = false,
                enabled = canStart,
                onStart = {
                    lastError = null
                    val vk = vulkanCheck ?: DiagnosticsExporter.probeVulkan().also { vulkanCheck = it }
                    if (!vk.supported) {
                        showUnsupportedDialog = true
                        return@SessionCTA
                    }
                    if (prefs.load().trustedOverlay && LsfgAccessibilityService.instance == null) {
                        lastError = ctx.getString(R.string.trusted_overlay_not_connected)
                        Toast.makeText(ctx, lastError, Toast.LENGTH_LONG).show()
                        ctx.startActivity(
                            Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)
                                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
                        )
                        return@SessionCTA
                    }
                    if (!Settings.canDrawOverlays(ctx)) {
                        val uri = Uri.parse("package:${ctx.packageName}")
                        val intent = Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, uri)
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                        ctx.startActivity(intent)
                        lastError = ctx.getString(R.string.perm_overlay_missing)
                        return@SessionCTA
                    }
                    val targetPkg = state.targetPackage
                    pendingTargetPkg = targetPkg
                    if (targetPkg != null) {
                        ctx.packageManager.getLaunchIntentForPackage(targetPkg)?.let { launch ->
                            ctx.startActivity(launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
                        }
                    }
                    if (state.captureSource == CaptureSource.SHIZUKU) {
                        val startShizukuHybrid = {
                            ContextCompat.startForegroundService(
                                ctx,
                                LsfgForegroundService.buildShizukuStartIntent(
                                    ctx = ctx,
                                    targetPackage = targetPkg,
                                    fpsCounter = prefs.load().fpsCounterEnabled,
                                ),
                            )
                        }
                        val ready = runCatching {
                            Shizuku.pingBinder() &&
                                Shizuku.checkSelfPermission() == android.content.pm.PackageManager.PERMISSION_GRANTED
                        }.getOrDefault(false)
                        if (ready) {
                            startShizukuHybrid()
                        } else {
                            shizukuPermissionRetry = startShizukuHybrid
                            runCatching { ShizukuCaptureEngine.requestPermission(SHIZUKU_PERMISSION_REQUEST) }
                                .onFailure {
                                    lastError = "Shizuku is not running or is too old. Start Shizuku, then try again."
                                    shizukuPermissionRetry = null
                                }
                        }
                        return@SessionCTA
                    }
                    if (state.captureSource == CaptureSource.ROOT) {
                        ContextCompat.startForegroundService(
                            ctx,
                            LsfgForegroundService.buildRootStartIntent(
                                ctx = ctx,
                                targetPackage = targetPkg,
                                fpsCounter = prefs.load().fpsCounterEnabled,
                            ),
                        )
                        return@SessionCTA
                    }
                    pendingCaptureSource = CaptureSource.MEDIA_PROJECTION
                    val captureIntent = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                        mpm.createScreenCaptureIntent(MediaProjectionConfig.createConfigForUserChoice())
                    } else {
                        mpm.createScreenCaptureIntent()
                    }
                    projectionLauncher.launch(captureIntent)
                },
                onStop = { LsfgForegroundService.stop(ctx) },
            )
            Spacer(Modifier.height(12.dp))
            Row(
                verticalAlignment = Alignment.Top,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Box(
                    modifier = Modifier
                        .size(6.dp)
                        .clip(CircleShape)
                        .padding(top = 6.dp),
                )
                Text(
                    text = if (canStart) when (state.captureSource) {
                        CaptureSource.SHIZUKU ->
                            "Ready to start in Shizuku capture mode. Frames are captured from the target UID so the LSFG overlay is not fed back into itself."
                        CaptureSource.ROOT ->
                            "Ready to start in root capture mode. Frames are captured from the target UID with root privilege — no recording dialog."
                        else ->
                            "Ready to start. When Android asks what to share, choose the target app, not the entire screen."
                    } else "Complete steps 1 and 2 below to enable the session.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            if (lastError != null) {
                Spacer(Modifier.height(8.dp))
                Text(
                    text = lastError!!,
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall,
                )
            }

        }

        // Unsupported GPU warning banner (shown immediately after probe completes)
        val unsupportedVk = vulkanCheck?.takeIf { !it.supported }
        if (unsupportedVk != null) {
            LsfgCard {
                Row(
                    verticalAlignment = Alignment.Top,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Icon(
                        imageVector = Icons.Filled.Warning,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.error,
                        modifier = Modifier.size(20.dp),
                    )
                    Column {
                        Text(
                            text = stringResource(R.string.vulkan_unsupported_banner_title).uppercase(),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.error,
                        )
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = stringResource(
                                R.string.vulkan_unsupported_body,
                                unsupportedVk.gpuName,
                                unsupportedVk.effectiveApi,
                                unsupportedVk.failureReason.ifBlank { "unknown" },
                            ),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }

        if (state.captureSource == CaptureSource.SHIZUKU) {
            LsfgCard {
                Column {
                    Text(
                        text = "SHIZUKU CAPTURE",
                        style = MaterialTheme.typography.labelSmall,
                        color = LsfgPrimary,
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = "Uses Shizuku's privileged UID-filtered capture for the target app, avoiding MediaProjection overlay feedback. Requires the Shizuku app, Shizuku permission, and ADB or wireless debugging active before starting.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        if (state.captureSource == CaptureSource.ROOT) {
            LsfgCard {
                Column {
                    Text(
                        text = "ROOT CAPTURE",
                        style = MaterialTheme.typography.labelSmall,
                        color = LsfgPrimary,
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = "Uses root UID-filtered capture for the target app — no MediaProjection consent dialog. Requires root access granted to LLS in your root manager (Magisk / KernelSU / APatch).",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        // Steps — 5 cards grouped by concept (prerequisite → target → frame gen/pacing →
        // image quality → display). Post-process accelerators (GPU/NPU/CPU) are no longer
        // separate top-level steps; they share the "Image quality" screen.
        StepCard(
            number = 1,
            title = stringResource(R.string.nav_app),
            subtitle = state.targetPackage ?: stringResource(R.string.home_no_app_selected),
            status = if (state.targetPackage != null) StatusTone.Good else StatusTone.Neutral,
            statusLabel = if (state.targetPackage != null) {
                stringResource(R.string.status_set)
            } else {
                stringResource(R.string.status_required)
            },
            onClick = { nav.navigate(Routes.APP_PICKER) },
        )

        val frameGenSummary = if (state.lsfgEnabled) {
            "ZeroFG 1.3.0 · ${state.multiplier}×" + if (state.animeMode) " · ${stringResource(R.string.param_anime_mode)}" else ""
        } else {
            stringResource(R.string.status_off)
        }
        StepCard(
            number = 2,
            title = stringResource(R.string.nav_framegen_pacing),
            subtitle = frameGenSummary,
            status = if (state.lsfgEnabled) StatusTone.Good else StatusTone.Neutral,
            statusLabel = if (state.lsfgEnabled) stringResource(R.string.status_on) else stringResource(R.string.status_off),
            onClick = { nav.navigate(Routes.PARAMS_FRAMEGEN_PACING) },
        )

        if (SHOW_IMAGE_QUALITY) {
            val imageQualitySummary = buildString {
                val parts = mutableListOf<String>()
                if (state.gpuPostProcessingEnabled) parts += "GPU " + gpuMethodLabel(state.gpuPostProcessingMethod)
                if (state.npuPostProcessingEnabled) parts += "NPU ${(state.npuAmount * 100f).toInt()}%"
                if (state.cpuPostProcessingEnabled) parts += "CPU ${(state.cpuStrength * 100f).toInt()}%"
                if (parts.isEmpty()) append("Off") else append(parts.joinToString(" · "))
            }
            val imageQualityOn = state.gpuPostProcessingEnabled ||
                state.npuPostProcessingEnabled ||
                state.cpuPostProcessingEnabled
            StepCard(
                number = 4,
                title = stringResource(R.string.nav_image_quality),
                subtitle = imageQualitySummary,
                status = if (imageQualityOn) StatusTone.Good else StatusTone.Neutral,
                statusLabel = if (imageQualityOn) "On" else "Off",
                onClick = { nav.navigate(Routes.PARAMS_IMAGE_QUALITY) },
            )
        }

        val overlayDisplaySummary = buildString {
            append(
                when (state.captureSource) {
                    CaptureSource.SHIZUKU -> "Shizuku capture"
                    CaptureSource.ROOT -> "Root capture"
                    else -> "MediaProjection"
                },
            )
            append(" · ")
            append(
                when (state.drawerEdge) {
                    com.lsfg.android.prefs.DrawerEdge.LEFT -> "left handle"
                    com.lsfg.android.prefs.DrawerEdge.RIGHT -> "right handle"
                    com.lsfg.android.prefs.DrawerEdge.TOP -> "top handle"
                    com.lsfg.android.prefs.DrawerEdge.BOTTOM -> "bottom handle"
                },
            )
            if (state.fpsCounterEnabled) append(" · FPS")
        }
        StepCard(
            number = if (SHOW_IMAGE_QUALITY) 4 else 3,
            title = stringResource(R.string.nav_overlay_display),
            subtitle = overlayDisplaySummary,
            status = StatusTone.Neutral,
            statusLabel = when (state.captureSource) {
                CaptureSource.SHIZUKU -> "Shizuku"
                CaptureSource.ROOT -> "Root"
                else -> "MP"
            },
            onClick = { nav.navigate(Routes.OVERLAY_DISPLAY) },
        )

        val autoCount = state.autoEnabledApps.size
        val autoSubtitle = if (autoCount == 0) {
            stringResource(R.string.automatic_overlay_count_zero)
        } else {
            stringResource(R.string.automatic_overlay_count_n, autoCount)
        }
        StepCard(
            number = if (SHOW_IMAGE_QUALITY) 5 else 4,
            title = stringResource(R.string.nav_automatic_overlay),
            subtitle = autoSubtitle,
            status = if (autoCount > 0) StatusTone.Good else StatusTone.Neutral,
            statusLabel = if (autoCount > 0) stringResource(R.string.status_on) else stringResource(R.string.status_off),
            onClick = { nav.navigate(Routes.AUTOMATIC_OVERLAY) },
        )

        // Language selector card (System / English / 繁體中文)
        var currentLang by remember { mutableStateOf(com.lsfg.android.prefs.LocaleHelper.getSavedLanguage(ctx)) }
        LsfgCard {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = stringResource(R.string.section_language).uppercase(),
                    style = MaterialTheme.typography.labelSmall,
                    color = LsfgPrimary,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    val options = listOf(
                        com.lsfg.android.prefs.AppLanguage.SYSTEM to stringResource(R.string.lang_system),
                        com.lsfg.android.prefs.AppLanguage.ENGLISH to stringResource(R.string.lang_english),
                        com.lsfg.android.prefs.AppLanguage.TRADITIONAL_CHINESE to stringResource(R.string.lang_zh_tw),
                    )
                    options.forEach { (lang, label) ->
                        androidx.compose.material3.FilterChip(
                            selected = currentLang == lang,
                            onClick = {
                                if (currentLang != lang) {
                                    currentLang = lang
                                    com.lsfg.android.prefs.LocaleHelper.setSavedLanguage(ctx, lang)
                                    (ctx as? android.app.Activity)?.recreate()
                                }
                            },
                            label = { Text(label) },
                            modifier = Modifier.weight(1f),
                        )
                    }
                }
            }
        }

        // Footer actions & diagnostics
        val a11yConnected = LsfgAccessibilityService.instance != null
        LsfgCard {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = stringResource(R.string.diag_section_title).uppercase(),
                    style = MaterialTheme.typography.labelSmall,
                    color = LsfgPrimary,
                )
                val vkResult = vulkanCheck
                if (vkResult != null) {
                    Text(
                        text = if (vkResult.supported) {
                            stringResource(R.string.diag_gpu_status_ok, vkResult.gpuName, vkResult.effectiveApi)
                        } else {
                            stringResource(R.string.diag_gpu_status_fail, vkResult.gpuName, vkResult.effectiveApi)
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = if (vkResult.supported) LsfgStatusGood else MaterialTheme.colorScheme.error,
                    )
                }
                Text(
                    text = if (a11yConnected) {
                        stringResource(R.string.diag_a11y_connected)
                    } else {
                        stringResource(R.string.diag_a11y_not_connected)
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = if (a11yConnected) LsfgStatusGood else LsfgStatusWarn,
                )
                Spacer(Modifier.height(2.dp))
                LsfgSecondaryButton(
                    text = stringResource(R.string.nav_tutorial),
                    onClick = { nav.navigate(Routes.TUTORIAL) },
                    leadingIcon = Icons.Filled.School,
                    modifier = Modifier.fillMaxWidth(),
                )
                LsfgSecondaryButton(
                    text = stringResource(R.string.diag_export_file),
                    onClick = {
                        val intent = DiagnosticsExporter.buildShareIntent(ctx)
                        ctx.startActivity(
                            Intent.createChooser(intent, ctx.getString(R.string.diag_export_file))
                                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
                        )
                    },
                    leadingIcon = Icons.Filled.BugReport,
                    modifier = Modifier.fillMaxWidth(),
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    LsfgSecondaryButton(
                        text = stringResource(R.string.diag_copy_clipboard),
                        onClick = {
                            DiagnosticsExporter.copySummaryToClipboard(ctx)
                            Toast.makeText(ctx, R.string.diag_copied_toast, Toast.LENGTH_SHORT).show()
                        },
                        leadingIcon = Icons.Filled.ContentCopy,
                        modifier = Modifier.weight(1f),
                    )
                    LsfgSecondaryButton(
                        text = stringResource(R.string.diag_clear_logs),
                        onClick = {
                            DiagnosticsExporter.clearLogs(ctx)
                            Toast.makeText(ctx, R.string.diag_cleared_toast, Toast.LENGTH_SHORT).show()
                        },
                        leadingIcon = Icons.Filled.DeleteOutline,
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        }

        Spacer(Modifier.height(8.dp))
        Text(
            text = "v${versionName(ctx)}",
            style = MaterialTheme.typography.labelSmall.copy(
                fontWeight = FontWeight.Normal,
                fontSize = 11.sp,
            ),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.align(Alignment.CenterHorizontally),
        )
    }
}

@Composable
private fun IconChip(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    tint: Color,
    onClick: () -> Unit,
) {
    Box(
        modifier = Modifier
            .size(40.dp)
            .clip(CircleShape)
            .clickable { onClick() },
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            imageVector = icon,
            contentDescription = null,
            tint = tint,
            modifier = Modifier.size(20.dp),
        )
    }
}

private fun versionName(ctx: Context): String {
    return runCatching {
        ctx.packageManager.getPackageInfo(ctx.packageName, 0).versionName ?: "—"
    }.getOrDefault("—")
}

private const val SHIZUKU_PERMISSION_REQUEST = 6104

private fun gpuMethodLabel(m: com.lsfg.android.prefs.GpuPostProcessingMethod): String = when (m) {
    com.lsfg.android.prefs.GpuPostProcessingMethod.FSR1_EASU_RCAS -> "FSR1"
    com.lsfg.android.prefs.GpuPostProcessingMethod.AMD_CAS -> "CAS"
    com.lsfg.android.prefs.GpuPostProcessingMethod.NVIDIA_NIS -> "NIS"
    com.lsfg.android.prefs.GpuPostProcessingMethod.LANCZOS -> "Lanczos"
    com.lsfg.android.prefs.GpuPostProcessingMethod.BICUBIC -> "Bicubic"
    com.lsfg.android.prefs.GpuPostProcessingMethod.BILINEAR -> "Bilinear"
    com.lsfg.android.prefs.GpuPostProcessingMethod.CATMULL_ROM -> "Catmull"
    com.lsfg.android.prefs.GpuPostProcessingMethod.MITCHELL_NETRAVALI -> "Mitchell"
    com.lsfg.android.prefs.GpuPostProcessingMethod.ANIME4K_ULTRAFAST -> "Anime4K Fast"
    com.lsfg.android.prefs.GpuPostProcessingMethod.ANIME4K_RESTORE -> "Anime4K Restore"
    com.lsfg.android.prefs.GpuPostProcessingMethod.XBRZ -> "xBRZ"
    com.lsfg.android.prefs.GpuPostProcessingMethod.EDGE_DIRECTED -> "Edge"
    com.lsfg.android.prefs.GpuPostProcessingMethod.UNSHARP_MASK -> "Unsharp"
    com.lsfg.android.prefs.GpuPostProcessingMethod.LUMA_SHARPEN -> "Luma"
    com.lsfg.android.prefs.GpuPostProcessingMethod.CONTRAST_ADAPTIVE -> "Contrast"
    com.lsfg.android.prefs.GpuPostProcessingMethod.DEBAND -> "Deband"
    com.lsfg.android.prefs.GpuPostProcessingMethod.SGSR_V1 -> "SGSR v1"
}
