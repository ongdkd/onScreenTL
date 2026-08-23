package com.onscreentl.mobile.overlay

import android.graphics.Rect

data class OverlayItem(
    val sourceBounds: Rect,
    val translatedText: String,
)
