package com.onscreentl.mobile.service

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.graphics.Rect
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.view.WindowManager
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.chinese.ChineseTextRecognizerOptions
import com.google.mlkit.vision.text.japanese.JapaneseTextRecognizerOptions
import com.onscreentl.mobile.MainActivity
import com.onscreentl.mobile.R
import com.onscreentl.mobile.data.SettingsStore
import com.onscreentl.mobile.data.TranslationClient
import com.onscreentl.mobile.data.containsCjk
import com.onscreentl.mobile.model.AppSettings
import com.onscreentl.mobile.model.TextMode
import com.onscreentl.mobile.overlay.OverlayItem
import com.onscreentl.mobile.overlay.OverlayWindow
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class ScreenTranslationService : Service() {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val processing = AtomicBoolean(false)
    private val translationExecutor = Executors.newSingleThreadExecutor()
    private val translationClient = TranslationClient()
    private lateinit var captureThread: HandlerThread
    private lateinit var captureHandler: Handler
    private lateinit var overlayWindow: OverlayWindow
    private lateinit var settings: AppSettings
    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var recognizer: TextRecognizer? = null
    private var captureWidth = 1
    private var captureHeight = 1
    private var lastCaptureAt = 0L
    private var lastSignature = ""
    private var overlayVisible = true
    private var shuttingDown = false

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            if (!shuttingDown) {
                setStatus(TranslationPhase.IDLE, "Screen sharing ended")
                stopSelf()
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        captureThread = HandlerThread("OnScreenTL-capture").also { it.start() }
        captureHandler = Handler(captureThread.looper)
        overlayWindow = OverlayWindow(this)
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> startSession(intent)
            ACTION_TOGGLE_OVERLAY -> toggleOverlay()
            ACTION_STOP -> stopSelf()
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun startSession(intent: Intent) {
        if (mediaProjection != null) return
        if (!Settings.canDrawOverlays(this)) {
            setStatus(TranslationPhase.ERROR, "Allow display over other apps, then start again")
            stopSelf()
            return
        }
        val projectionData = projectionData(intent)
        if (projectionData == null) {
            setStatus(TranslationPhase.ERROR, "Screen-capture permission was not received")
            stopSelf()
            return
        }

        settings = SettingsStore(this).load()
        setStatus(TranslationPhase.STARTING, "Preparing ${settings.sourceLanguage.label} OCR…")
        startAsProjectionForeground(buildNotification())

        val manager = getSystemService(MediaProjectionManager::class.java)
        mediaProjection = manager.getMediaProjection(Activity.RESULT_OK, projectionData)?.also {
            it.registerCallback(projectionCallback, captureHandler)
        }
        recognizer = if (settings.sourceLanguage.usesJapaneseRecognizer) {
            TextRecognition.getClient(JapaneseTextRecognizerOptions.Builder().build())
        } else {
            TextRecognition.getClient(ChineseTextRecognizerOptions.Builder().build())
        }
        startCapture()
        setStatus(TranslationPhase.SCANNING, "Watching the ${settings.captureBand.label.lowercase()} scan band")
    }

    private fun startCapture() {
        val windowManager = getSystemService(WindowManager::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = windowManager.maximumWindowMetrics.bounds
            captureWidth = bounds.width()
            captureHeight = bounds.height()
        } else {
            @Suppress("DEPRECATION")
            val display = windowManager.defaultDisplay
            val size = android.graphics.Point()
            @Suppress("DEPRECATION")
            display.getRealSize(size)
            captureWidth = size.x
            captureHeight = size.y
        }
        val density = resources.displayMetrics.densityDpi
        imageReader = ImageReader.newInstance(
            captureWidth,
            captureHeight,
            PixelFormat.RGBA_8888,
            2,
        ).also { reader ->
            reader.setOnImageAvailableListener(::onImageAvailable, captureHandler)
        }
        virtualDisplay = mediaProjection?.createVirtualDisplay(
            "OnScreenTL-capture",
            captureWidth,
            captureHeight,
            density,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader?.surface,
            null,
            captureHandler,
        )
    }

    private fun onImageAvailable(reader: ImageReader) {
        val image = reader.acquireLatestImage() ?: return
        val now = SystemClock.elapsedRealtime()
        if (now - lastCaptureAt < settings.scanIntervalMs || !processing.compareAndSet(false, true)) {
            image.close()
            return
        }
        lastCaptureAt = now

        val fullBitmap = try {
            image.toBitmap(captureWidth, captureHeight)
        } catch (error: Throwable) {
            image.close()
            processing.set(false)
            reportRecoverableError("Could not read the captured frame", error)
            return
        }
        image.close()
        val cropBounds = settings.captureBand.cropRect(fullBitmap.width, fullBitmap.height)
        val croppedBitmap = Bitmap.createBitmap(
            fullBitmap,
            cropBounds.left,
            cropBounds.top,
            cropBounds.width(),
            cropBounds.height(),
        )
        if (croppedBitmap !== fullBitmap) fullBitmap.recycle()
        val activeRecognizer = recognizer
        if (activeRecognizer == null) {
            croppedBitmap.recycle()
            processing.set(false)
            return
        }
        activeRecognizer.process(InputImage.fromBitmap(croppedBitmap, 0))
            .addOnSuccessListener { result ->
                val blocks = sourceBlocks(result, cropBounds.top)
                croppedBitmap.recycle()
                translateBlocks(blocks)
            }
            .addOnFailureListener { error ->
                croppedBitmap.recycle()
                processing.set(false)
                reportRecoverableError("OCR could not read this frame", error)
            }
    }

    private fun sourceBlocks(result: Text, verticalOffset: Int): List<SourceBlock> {
        val detected = result.textBlocks.mapNotNull { block ->
            val text = block.text.trim()
            val bounds = block.boundingBox
            if (bounds == null || text.isEmpty() || !containsCjk(text)) return@mapNotNull null
            SourceBlock(text, Rect(bounds).apply { offset(0, verticalOffset) })
        }.take(MAX_BLOCKS)
        if (detected.size <= 1 || settings.textMode == TextMode.AUTO || settings.textMode == TextMode.UI) {
            return detected
        }
        val combinedBounds = Rect(detected.first().bounds)
        detected.drop(1).forEach { combinedBounds.union(it.bounds) }
        return listOf(SourceBlock(detected.joinToString("\n") { it.text }, combinedBounds))
    }

    private fun translateBlocks(blocks: List<SourceBlock>) {
        val signature = blocks.joinToString("\u0000") {
            val box = it.bounds
            "${it.text}:${box.left / 8},${box.top / 8},${box.right / 8},${box.bottom / 8}"
        }
        if (signature == lastSignature) {
            processing.set(false)
            return
        }
        lastSignature = signature
        if (blocks.isEmpty()) {
            mainHandler.post { overlayWindow.clear() }
            processing.set(false)
            return
        }

        translationExecutor.execute {
            try {
                val translated = blocks.mapNotNull { block ->
                    translationClient.translate(block.text, settings)
                        .takeIf(String::isNotBlank)
                        ?.let { OverlayItem(block.bounds, it) }
                }
                mainHandler.post {
                    if (shuttingDown) {
                        processing.set(false)
                        return@post
                    }
                    overlayWindow.show(translated, captureWidth, captureHeight, settings.overlayOpacity)
                    setStatus(
                        TranslationPhase.SCANNING,
                        if (translated.isEmpty()) "Scanning for readable text" else "Translation updated",
                    )
                    processing.set(false)
                }
            } catch (error: Throwable) {
                lastSignature = ""
                processing.set(false)
                if (!shuttingDown) reportRecoverableError("Translation failed", error)
            }
        }
    }

    private fun toggleOverlay() {
        overlayVisible = overlayWindow.toggleVisibility()
        setStatus(
            if (overlayVisible) TranslationPhase.SCANNING else TranslationPhase.PAUSED,
            if (overlayVisible) "Translation overlay visible" else "Overlay hidden; scanning continues",
        )
        getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, buildNotification())
    }

    private fun reportRecoverableError(summary: String, error: Throwable) {
        val detail = error.message?.take(120)?.takeIf(String::isNotBlank)
        setStatus(TranslationPhase.ERROR, listOfNotNull(summary, detail).joinToString(": "))
    }

    private fun setStatus(phase: TranslationPhase, message: String) {
        TranslationRuntime.update(phase, message)
        sendBroadcast(
            Intent(ACTION_STATUS)
                .setPackage(packageName)
                .putExtra(EXTRA_PHASE, phase.name)
                .putExtra(EXTRA_MESSAGE, message),
        )
    }

    private fun startAsProjectionForeground(notification: Notification) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun buildNotification(): Notification {
        val immutable = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        val openApp = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), immutable)
        val toggle = PendingIntent.getService(
            this,
            1,
            Intent(this, ScreenTranslationService::class.java).setAction(ACTION_TOGGLE_OVERLAY),
            immutable,
        )
        val stop = PendingIntent.getService(
            this,
            2,
            Intent(this, ScreenTranslationService::class.java).setAction(ACTION_STOP),
            immutable,
        )
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        return builder
            .setSmallIcon(R.drawable.ic_scan)
            .setContentTitle("OnScreenTL is watching the screen")
            .setContentText(if (overlayVisible) "Live overlay is visible" else "Overlay hidden; scanning continues")
            .setContentIntent(openApp)
            .setOngoing(true)
            .setCategory(Notification.CATEGORY_SERVICE)
            .addAction(0, if (overlayVisible) "Hide overlay" else "Show overlay", toggle)
            .addAction(0, "Stop", stop)
            .build()
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Live screen translation",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Controls the active screen-translation session."
            setShowBadge(false)
        }
        getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
    }

    @Suppress("DEPRECATION")
    private fun projectionData(intent: Intent): Intent? = if (Build.VERSION.SDK_INT >= 33) {
        intent.getParcelableExtra(EXTRA_PROJECTION_DATA, Intent::class.java)
    } else {
        intent.getParcelableExtra(EXTRA_PROJECTION_DATA)
    }

    override fun onDestroy() {
        shuttingDown = true
        imageReader?.setOnImageAvailableListener(null, null)
        virtualDisplay?.release()
        imageReader?.close()
        recognizer?.close()
        mediaProjection?.unregisterCallback(projectionCallback)
        mediaProjection?.stop()
        overlayWindow.close()
        translationExecutor.shutdownNow()
        captureThread.quitSafely()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } else {
            @Suppress("DEPRECATION")
            stopForeground(true)
        }
        setStatus(TranslationPhase.IDLE, "Ready to translate")
        super.onDestroy()
    }

    private fun Image.toBitmap(width: Int, height: Int): Bitmap {
        val plane = planes.first()
        val buffer = plane.buffer.apply { rewind() }
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val paddedWidth = width + (rowStride - pixelStride * width) / pixelStride
        val padded = Bitmap.createBitmap(paddedWidth, height, Bitmap.Config.ARGB_8888)
        padded.copyPixelsFromBuffer(buffer)
        if (paddedWidth == width) return padded
        return Bitmap.createBitmap(padded, 0, 0, width, height).also { padded.recycle() }
    }

    private data class SourceBlock(val text: String, val bounds: Rect)

    companion object {
        const val ACTION_STATUS = "com.onscreentl.mobile.STATUS"
        const val EXTRA_PHASE = "phase"
        const val EXTRA_MESSAGE = "message"
        private const val ACTION_START = "com.onscreentl.mobile.START"
        private const val ACTION_STOP = "com.onscreentl.mobile.STOP"
        private const val ACTION_TOGGLE_OVERLAY = "com.onscreentl.mobile.TOGGLE_OVERLAY"
        private const val EXTRA_PROJECTION_DATA = "projection-data"
        private const val CHANNEL_ID = "live-translation"
        private const val NOTIFICATION_ID = 1107
        private const val MAX_BLOCKS = 8

        fun startIntent(context: Context, projectionData: Intent): Intent =
            Intent(context, ScreenTranslationService::class.java)
                .setAction(ACTION_START)
                .putExtra(EXTRA_PROJECTION_DATA, projectionData)

        fun stopIntent(context: Context): Intent =
            Intent(context, ScreenTranslationService::class.java).setAction(ACTION_STOP)
    }
}
