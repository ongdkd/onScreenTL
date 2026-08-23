package com.onscreentl.mobile.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

object AppColors {
    val Ink = Color(0xFF08111F)
    val Panel = Color(0xFF12223A)
    val PanelLifted = Color(0xFF1A2C48)
    val Cyan = Color(0xFF49D9FF)
    val Violet = Color(0xFF8B7CFF)
    val Paper = Color(0xFFF4F8FF)
    val Muted = Color(0xFFA8B7CC)
    val Stop = Color(0xFFFF6B6B)
    val Success = Color(0xFF70E1B2)
}

private val DarkScheme = darkColorScheme(
    primary = AppColors.Cyan,
    onPrimary = AppColors.Ink,
    secondary = AppColors.Violet,
    background = AppColors.Ink,
    onBackground = AppColors.Paper,
    surface = AppColors.Panel,
    onSurface = AppColors.Paper,
    error = AppColors.Stop,
)

private val LightScheme = lightColorScheme(
    primary = Color(0xFF00677A),
    onPrimary = Color.White,
    secondary = Color(0xFF5446BE),
    background = Color(0xFFF3F7FC),
    onBackground = AppColors.Ink,
    surface = Color.White,
    onSurface = AppColors.Ink,
    error = Color(0xFFBA1A1A),
)

@Composable
fun OnScreenTlTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = if (isSystemInDarkTheme()) DarkScheme else LightScheme,
        typography = MaterialTheme.typography.copy(
            displaySmall = TextStyle(
                fontFamily = FontFamily.SansSerif,
                fontWeight = FontWeight.Black,
                fontSize = 34.sp,
                lineHeight = 36.sp,
                letterSpacing = (-1.1).sp,
            ),
            titleLarge = TextStyle(
                fontFamily = FontFamily.SansSerif,
                fontWeight = FontWeight.Bold,
                fontSize = 21.sp,
                lineHeight = 26.sp,
            ),
            bodyLarge = TextStyle(
                fontFamily = FontFamily.SansSerif,
                fontWeight = FontWeight.Normal,
                fontSize = 16.sp,
                lineHeight = 23.sp,
            ),
            labelSmall = TextStyle(
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Medium,
                fontSize = 11.sp,
                lineHeight = 15.sp,
                letterSpacing = 0.6.sp,
            ),
        ),
        content = content,
    )
}
