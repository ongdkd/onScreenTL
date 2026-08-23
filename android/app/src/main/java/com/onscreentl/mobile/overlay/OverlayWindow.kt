package com.onscreentl.mobile.overlay

import android.content.Context
import android.graphics.PixelFormat
import android.os.Build
import android.view.Gravity
import android.view.WindowManager

class OverlayWindow(context: Context) {
    private val windowManager = context.getSystemService(WindowManager::class.java)
    private val view = TranslationOverlayView(context)
    private var attached = false
    private var hidden = false

    fun show(
        items: List<OverlayItem>,
        sourceWidth: Int,
        sourceHeight: Int,
        opacity: Float,
    ) {
        attachIfNeeded()
        view.visibility = if (hidden) android.view.View.GONE else android.view.View.VISIBLE
        view.render(items, sourceWidth, sourceHeight, opacity)
    }

    fun clear() {
        if (attached) view.render(emptyList(), 1, 1, 0.48f)
    }

    fun toggleVisibility(): Boolean {
        hidden = !hidden
        if (attached) {
            view.visibility = if (hidden) android.view.View.GONE else android.view.View.VISIBLE
        }
        return !hidden
    }

    fun close() {
        if (attached) {
            windowManager.removeView(view)
            attached = false
        }
    }

    private fun attachIfNeeded() {
        if (attached) return
        val windowType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }
        val flags = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS or
            WindowManager.LayoutParams.FLAG_SECURE
        val parameters = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            windowType,
            flags,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
        }
        windowManager.addView(view, parameters)
        attached = true
    }
}
