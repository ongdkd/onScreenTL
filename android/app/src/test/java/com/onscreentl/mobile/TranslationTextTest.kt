package com.onscreentl.mobile

import com.onscreentl.mobile.data.containsCjk
import com.onscreentl.mobile.data.normalizeRecognizedText
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TranslationTextTest {
    @Test
    fun detectsSupportedJapaneseAndChineseScripts() {
        assertTrue(containsCjk("星界の物語"))
        assertTrue(containsCjk("开始游戏"))
        assertFalse(containsCjk("Start game"))
    }

    @Test
    fun removesBlankOcrLinesWithoutFlatteningDialogue() {
        assertEquals(
            "こんにちは\n旅人さん",
            normalizeRecognizedText("  こんにちは  \n\n 旅人さん "),
        )
    }
}
