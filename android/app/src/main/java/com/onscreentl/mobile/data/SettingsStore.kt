package com.onscreentl.mobile.data

import android.content.Context
import com.onscreentl.mobile.model.AppSettings
import com.onscreentl.mobile.model.CaptureBand
import com.onscreentl.mobile.model.SourceLanguage
import com.onscreentl.mobile.model.TargetLanguage
import com.onscreentl.mobile.model.TextMode
import com.onscreentl.mobile.model.TranslationProvider

class SettingsStore(context: Context) {
    private val preferences = context.getSharedPreferences("mobile-settings", Context.MODE_PRIVATE)

    fun load(): AppSettings = AppSettings(
        sourceLanguage = enumValue(
            preferences.getString(KEY_SOURCE, null),
            SourceLanguage.JAPANESE,
        ),
        targetLanguage = enumValue(
            preferences.getString(KEY_TARGET, null),
            TargetLanguage.ENGLISH,
        ),
        provider = enumValue(
            preferences.getString(KEY_PROVIDER, null),
            TranslationProvider.GOOGLE,
        ),
        textMode = enumValue(preferences.getString(KEY_MODE, null), TextMode.AUTO),
        captureBand = enumValue(
            preferences.getString(KEY_BAND, null),
            CaptureBand.BOTTOM,
        ),
        deeplApiKey = preferences.getString(KEY_DEEPL_KEY, "").orEmpty(),
        overlayOpacity = preferences.getFloat(KEY_OPACITY, 0.48f).coerceIn(0.20f, 0.82f),
        scanIntervalMs = preferences.getLong(KEY_INTERVAL, 700L).coerceIn(350L, 2_000L),
    )

    fun save(settings: AppSettings) {
        preferences.edit()
            .putString(KEY_SOURCE, settings.sourceLanguage.name)
            .putString(KEY_TARGET, settings.targetLanguage.name)
            .putString(KEY_PROVIDER, settings.provider.name)
            .putString(KEY_MODE, settings.textMode.name)
            .putString(KEY_BAND, settings.captureBand.name)
            .putString(KEY_DEEPL_KEY, settings.deeplApiKey)
            .putFloat(KEY_OPACITY, settings.overlayOpacity.coerceIn(0.20f, 0.82f))
            .putLong(KEY_INTERVAL, settings.scanIntervalMs.coerceIn(350L, 2_000L))
            .apply()
    }

    private inline fun <reified T : Enum<T>> enumValue(raw: String?, fallback: T): T =
        enumValues<T>().firstOrNull { it.name == raw } ?: fallback

    private companion object {
        const val KEY_SOURCE = "source"
        const val KEY_TARGET = "target"
        const val KEY_PROVIDER = "provider"
        const val KEY_MODE = "mode"
        const val KEY_BAND = "band"
        const val KEY_DEEPL_KEY = "deepl-key"
        const val KEY_OPACITY = "opacity"
        const val KEY_INTERVAL = "scan-interval"
    }
}
