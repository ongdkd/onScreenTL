package com.onscreentl.mobile

import android.Manifest
import android.app.Activity
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import com.onscreentl.mobile.data.SettingsStore
import com.onscreentl.mobile.model.AppSettings
import com.onscreentl.mobile.service.ScreenTranslationService
import com.onscreentl.mobile.service.TranslationPhase
import com.onscreentl.mobile.service.TranslationRuntime
import com.onscreentl.mobile.service.TranslationStatus
import com.onscreentl.mobile.ui.MobileApp
import com.onscreentl.mobile.ui.OnScreenTlTheme

class MainActivity : ComponentActivity() {
    private lateinit var settingsStore: SettingsStore
    private var appSettings by mutableStateOf(AppSettings())
    private var status by mutableStateOf(TranslationRuntime.status)
    private var overlayGranted by mutableStateOf(false)
    private var pendingStart = false

    private val projectionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        pendingStart = false
        val data = result.data
        if (result.resultCode == Activity.RESULT_OK && data != null) {
            status = TranslationStatus(TranslationPhase.STARTING, "Starting screen capture…")
            ContextCompat.startForegroundService(
                this,
                ScreenTranslationService.startIntent(this, data),
            )
        } else {
            status = TranslationStatus(TranslationPhase.IDLE, "Screen capture was cancelled")
        }
    }

    private val overlayPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) {
        overlayGranted = Settings.canDrawOverlays(this)
        if (pendingStart && overlayGranted) requestNotificationThenProjection()
    }

    private val notificationPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) {
        if (pendingStart) launchProjectionConsent()
    }

    private val statusReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val rawPhase = intent?.getStringExtra(ScreenTranslationService.EXTRA_PHASE)
            val phase = TranslationPhase.entries.firstOrNull { it.name == rawPhase }
                ?: TranslationPhase.IDLE
            val message = intent?.getStringExtra(ScreenTranslationService.EXTRA_MESSAGE)
                ?: "Ready to translate"
            status = TranslationStatus(phase, message)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        settingsStore = SettingsStore(this)
        appSettings = settingsStore.load()
        status = TranslationRuntime.status
        overlayGranted = Settings.canDrawOverlays(this)
        setContent {
            OnScreenTlTheme {
                MobileApp(
                    settings = appSettings,
                    status = status,
                    overlayPermissionGranted = overlayGranted,
                    onSettingsChange = ::saveSettings,
                    onRequestOverlayPermission = ::openOverlayPermission,
                    onStart = ::startTranslation,
                    onStop = ::stopTranslation,
                )
            }
        }
    }

    override fun onStart() {
        super.onStart()
        ContextCompat.registerReceiver(
            this,
            statusReceiver,
            IntentFilter(ScreenTranslationService.ACTION_STATUS),
            ContextCompat.RECEIVER_NOT_EXPORTED,
        )
        status = TranslationRuntime.status
    }

    override fun onResume() {
        super.onResume()
        overlayGranted = Settings.canDrawOverlays(this)
    }

    override fun onStop() {
        unregisterReceiver(statusReceiver)
        super.onStop()
    }

    private fun saveSettings(updated: AppSettings) {
        appSettings = updated
        settingsStore.save(updated)
    }

    private fun startTranslation() {
        pendingStart = true
        if (!overlayGranted) {
            openOverlayPermission()
            return
        }
        requestNotificationThenProjection()
    }

    private fun requestNotificationThenProjection() {
        if (
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            launchProjectionConsent()
        }
    }

    private fun launchProjectionConsent() {
        val manager = getSystemService(MediaProjectionManager::class.java)
        projectionLauncher.launch(manager.createScreenCaptureIntent())
    }

    private fun openOverlayPermission() {
        overlayPermissionLauncher.launch(
            Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName"),
            ),
        )
    }

    private fun stopTranslation() {
        pendingStart = false
        startService(ScreenTranslationService.stopIntent(this))
    }
}
