package com.onscreentl.mobile.overlay

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import android.util.AttributeSet
import android.view.View
import kotlin.math.max
import kotlin.math.min

class TranslationOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {
    private val density = resources.displayMetrics.density
    private val backgroundPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.BLACK }
    private val railPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = ACCENT }
    private val textPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private var items: List<OverlayItem> = emptyList()
    private var sourceWidth = 1
    private var sourceHeight = 1
    private var opacity = 0.48f

    fun render(
        translatedItems: List<OverlayItem>,
        captureWidth: Int,
        captureHeight: Int,
        backgroundOpacity: Float,
    ) {
        items = translatedItems
        sourceWidth = captureWidth.coerceAtLeast(1)
        sourceHeight = captureHeight.coerceAtLeast(1)
        opacity = backgroundOpacity.coerceIn(0.20f, 0.82f)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (items.isEmpty()) return
        val scaleX = width.toFloat() / sourceWidth
        val scaleY = height.toFloat() / sourceHeight
        val edge = 12f * density
        val gap = 7f * density

        items.forEach { item ->
            val source = item.sourceBounds
            val anchor = RectF(
                source.left * scaleX,
                source.top * scaleY,
                source.right * scaleX,
                source.bottom * scaleY,
            )
            val fontSize = (anchor.height() * 0.56f).coerceIn(15f * density, 25f * density)
            textPaint.textSize = fontSize
            val desiredWidth = max(anchor.width() * 1.45f, 170f * density)
            val boxWidth = min(desiredWidth, width - edge * 2).toInt().coerceAtLeast(1)
            val layout = StaticLayout.Builder
                .obtain(item.translatedText, 0, item.translatedText.length, textPaint, boxWidth - (28f * density).toInt())
                .setAlignment(Layout.Alignment.ALIGN_NORMAL)
                .setIncludePad(false)
                .setLineSpacing(0f, 1.05f)
                .setMaxLines(3)
                .setEllipsize(android.text.TextUtils.TruncateAt.END)
                .build()
            val boxHeight = layout.height + 18f * density
            val left = anchor.left.coerceIn(edge, max(edge, width - edge - boxWidth))
            val top = (anchor.centerY() - boxHeight / 2f)
                .coerceIn(edge, max(edge, height - edge - boxHeight))
            val box = RectF(left, top, left + boxWidth, top + boxHeight)

            backgroundPaint.alpha = (opacity * 255).toInt()
            canvas.drawRoundRect(box, 12f * density, 12f * density, backgroundPaint)
            canvas.drawRoundRect(
                RectF(box.left, box.top + gap, box.left + 3f * density, box.bottom - gap),
                2f * density,
                2f * density,
                railPaint,
            )
            canvas.save()
            canvas.translate(box.left + 17f * density, box.top + 9f * density)
            layout.draw(canvas)
            canvas.restore()
        }
    }

    private companion object {
        val ACCENT = Color.rgb(73, 217, 255)
    }
}
