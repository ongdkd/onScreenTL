package com.onscreentl.mobile

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithText
import org.junit.Rule
import org.junit.Test

class MobileAppTest {
    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun firstRunShowsPermissionAndStartActions() {
        composeRule.onNodeWithText("OnScreenTL").assertIsDisplayed()
        composeRule.onNodeWithText("Allow display over games").assertIsDisplayed()
        composeRule.onNodeWithText("Start over game").assertIsDisplayed()
    }
}
