package com.onscreentl.mobile

import com.onscreentl.mobile.model.AppSettings
import com.onscreentl.mobile.model.CaptureBand
import com.onscreentl.mobile.model.SourceLanguage
import com.onscreentl.mobile.model.TargetLanguage
import org.junit.Assert.assertEquals
import org.junit.Test

class AppSettingsTest {
    @Test
    fun defaultsMatchTheFastestFirstRunPath() {
        val settings = AppSettings()

        assertEquals(SourceLanguage.JAPANESE, settings.sourceLanguage)
        assertEquals(TargetLanguage.ENGLISH, settings.targetLanguage)
        assertEquals(CaptureBand.BOTTOM, settings.captureBand)
        assertEquals(700L, settings.scanIntervalMs)
    }
}
