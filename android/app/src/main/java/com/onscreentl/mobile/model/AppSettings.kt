package com.onscreentl.mobile.model

import android.graphics.Rect

enum class SourceLanguage(
    val label: String,
    val translationCode: String,
    val usesJapaneseRecognizer: Boolean,
) {
    JAPANESE("Japanese", "ja", true),
    CHINESE_SIMPLIFIED("简体中文", "zh-CN", false),
    CHINESE_TRADITIONAL("繁體中文", "zh-TW", false),
}

enum class TargetLanguage(val label: String, val translationCode: String, val deeplCode: String) {
    ENGLISH("English", "en", "EN"),
    THAI("ไทย", "th", "TH"),
}

enum class TranslationProvider(val label: String) {
    GOOGLE("Google"),
    DEEPL("DeepL"),
}

enum class TextMode(val label: String) {
    AUTO("Auto"),
    DIALOGUE("Dialogue"),
    UI("Menu / UI"),
    PARAGRAPH("Paragraph"),
}

enum class CaptureBand(val label: String, val startFraction: Float, val endFraction: Float) {
    TOP("Top", 0.04f, 0.40f),
    MIDDLE("Middle", 0.31f, 0.69f),
    BOTTOM("Bottom", 0.60f, 0.98f),
    FULL("Full", 0f, 1f),
    ;

    fun cropRect(width: Int, height: Int): Rect {
        require(width > 0 && height > 0) { "Capture dimensions must be positive." }
        val top = (height * startFraction).toInt().coerceIn(0, height - 1)
        val bottom = (height * endFraction).toInt().coerceIn(top + 1, height)
        return Rect(0, top, width, bottom)
    }
}

data class AppSettings(
    val sourceLanguage: SourceLanguage = SourceLanguage.JAPANESE,
    val targetLanguage: TargetLanguage = TargetLanguage.ENGLISH,
    val provider: TranslationProvider = TranslationProvider.GOOGLE,
    val textMode: TextMode = TextMode.AUTO,
    val captureBand: CaptureBand = CaptureBand.BOTTOM,
    val deeplApiKey: String = "",
    val overlayOpacity: Float = 0.48f,
    val scanIntervalMs: Long = 700L,
)
