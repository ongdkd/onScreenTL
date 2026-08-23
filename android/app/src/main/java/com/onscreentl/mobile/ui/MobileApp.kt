package com.onscreentl.mobile.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.onscreentl.mobile.model.AppSettings
import com.onscreentl.mobile.model.CaptureBand
import com.onscreentl.mobile.model.SourceLanguage
import com.onscreentl.mobile.model.TargetLanguage
import com.onscreentl.mobile.model.TextMode
import com.onscreentl.mobile.model.TranslationProvider
import com.onscreentl.mobile.service.TranslationPhase
import com.onscreentl.mobile.service.TranslationStatus
import kotlin.math.roundToInt

@Composable
fun MobileApp(
    settings: AppSettings,
    status: TranslationStatus,
    overlayPermissionGranted: Boolean,
    onSettingsChange: (AppSettings) -> Unit,
    onRequestOverlayPermission: () -> Unit,
    onStart: () -> Unit,
    onStop: () -> Unit,
) {
    val running = status.phase != TranslationPhase.IDLE
    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        bottomBar = {
            ActionBar(
                running = running,
                canStart = settings.provider != TranslationProvider.DEEPL || settings.deeplApiKey.isNotBlank(),
                onStart = onStart,
                onStop = onStop,
            )
        },
    ) { scaffoldPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(scaffoldPadding)
                .padding(horizontal = 18.dp)
                .statusBarsPadding(),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Header(status)
            ScanRail(settings.captureBand, status)
            PermissionCard(overlayPermissionGranted, onRequestOverlayPermission)

            SectionCard(
                eyebrow = "READ",
                title = "Game language",
                supporting = "OCR runs on the phone; screenshots are not uploaded.",
            ) {
                ChoiceRow(
                    options = SourceLanguage.entries.map { it.label },
                    selectedIndex = SourceLanguage.entries.indexOf(settings.sourceLanguage),
                    enabled = !running,
                    onSelected = { onSettingsChange(settings.copy(sourceLanguage = SourceLanguage.entries[it])) },
                )
            }

            SectionCard(eyebrow = "WRITE", title = "Translate into") {
                ChoiceRow(
                    options = TargetLanguage.entries.map { it.label },
                    selectedIndex = TargetLanguage.entries.indexOf(settings.targetLanguage),
                    enabled = !running,
                    onSelected = { onSettingsChange(settings.copy(targetLanguage = TargetLanguage.entries[it])) },
                )
            }

            SectionCard(
                eyebrow = "FRAME",
                title = "Scan band",
                supporting = "Choose the part of the game screen that usually contains text.",
            ) {
                ChoiceRow(
                    options = CaptureBand.entries.map { it.label },
                    selectedIndex = CaptureBand.entries.indexOf(settings.captureBand),
                    enabled = !running,
                    onSelected = { onSettingsChange(settings.copy(captureBand = CaptureBand.entries[it])) },
                )
                Spacer(Modifier.height(12.dp))
                Text(
                    "Text grouping",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.66f),
                )
                Spacer(Modifier.height(7.dp))
                ChoiceRow(
                    options = TextMode.entries.map { it.label },
                    selectedIndex = TextMode.entries.indexOf(settings.textMode),
                    enabled = !running,
                    onSelected = { onSettingsChange(settings.copy(textMode = TextMode.entries[it])) },
                )
            }

            SectionCard(
                eyebrow = "VOICE",
                title = "Translator",
                supporting = "Google is keyless for testing. DeepL is the dependable option.",
            ) {
                ChoiceRow(
                    options = TranslationProvider.entries.map { it.label },
                    selectedIndex = TranslationProvider.entries.indexOf(settings.provider),
                    enabled = !running,
                    onSelected = { onSettingsChange(settings.copy(provider = TranslationProvider.entries[it])) },
                )
                if (settings.provider == TranslationProvider.DEEPL) {
                    Spacer(Modifier.height(10.dp))
                    OutlinedTextField(
                        value = settings.deeplApiKey,
                        onValueChange = { onSettingsChange(settings.copy(deeplApiKey = it)) },
                        modifier = Modifier.fillMaxWidth(),
                        enabled = !running,
                        label = { Text("DeepL API key") },
                        supportingText = { Text("Stored only in this app's private settings.") },
                        singleLine = true,
                        visualTransformation = PasswordVisualTransformation(),
                    )
                }
            }

            SectionCard(eyebrow = "OVERLAY", title = "Readability") {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("Background", modifier = Modifier.weight(1f))
                    Text(
                        "${(settings.overlayOpacity * 100).roundToInt()}%",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
                Slider(
                    value = settings.overlayOpacity,
                    onValueChange = { onSettingsChange(settings.copy(overlayOpacity = it)) },
                    valueRange = 0.20f..0.82f,
                    enabled = !running,
                )
                Text(
                    "Scan interval",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.66f),
                )
                Spacer(Modifier.height(7.dp))
                val intervals = listOf(450L to "Fast", 700L to "Balanced", 1_200L to "Battery")
                ChoiceRow(
                    options = intervals.map { it.second },
                    selectedIndex = intervals.indices.minBy { kotlin.math.abs(intervals[it].first - settings.scanIntervalMs) },
                    enabled = !running,
                    onSelected = { onSettingsChange(settings.copy(scanIntervalMs = intervals[it].first)) },
                )
            }

            SafetyNote()
            Spacer(Modifier.height(8.dp))
        }
    }
}

@Composable
private fun Header(status: TranslationStatus) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 12.dp, bottom = 2.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(
            modifier = Modifier
                .size(46.dp)
                .clip(RoundedCornerShape(14.dp))
                .background(AppColors.Cyan),
            contentAlignment = Alignment.Center,
        ) {
            Text("訳", color = AppColors.Ink, fontSize = 23.sp, fontWeight = FontWeight.Black)
        }
        Column(modifier = Modifier.padding(start = 12.dp).weight(1f)) {
            Text("OnScreenTL", style = MaterialTheme.typography.titleLarge)
            Text(
                "ANDROID MVP  •  LOCAL OCR",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onBackground.copy(alpha = 0.62f),
            )
        }
        StatusDot(status.phase)
    }
}

@Composable
private fun StatusDot(phase: TranslationPhase) {
    val active = phase != TranslationPhase.IDLE
    Row(
        modifier = Modifier
            .clip(CircleShape)
            .background(
                if (active) AppColors.Success.copy(alpha = 0.15f)
                else MaterialTheme.colorScheme.onSurface.copy(alpha = 0.08f),
            )
            .padding(horizontal = 10.dp, vertical = 7.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Box(
            Modifier
                .size(7.dp)
                .clip(CircleShape)
                .background(if (active) AppColors.Success else AppColors.Muted),
        )
        Text(
            if (active) "LIVE" else "READY",
            style = MaterialTheme.typography.labelSmall,
            color = if (active) AppColors.Success else MaterialTheme.colorScheme.onSurface.copy(alpha = 0.72f),
        )
    }
}

@Composable
private fun ScanRail(band: CaptureBand, status: TranslationStatus) {
    Card(
        shape = RoundedCornerShape(24.dp),
        colors = CardDefaults.cardColors(containerColor = AppColors.Panel),
    ) {
        Column(Modifier.padding(18.dp)) {
            Row(verticalAlignment = Alignment.Bottom) {
                Column(Modifier.weight(1f)) {
                    Text(
                        if (status.phase == TranslationPhase.IDLE) "Aim once. Read continuously." else status.message,
                        style = MaterialTheme.typography.displaySmall,
                        color = AppColors.Paper,
                    )
                    Spacer(Modifier.height(7.dp))
                    Text(
                        "The cyan rail is the only screen area OCR watches.",
                        style = MaterialTheme.typography.bodyLarge,
                        color = AppColors.Muted,
                    )
                }
                Text(
                    band.label.uppercase(),
                    style = MaterialTheme.typography.labelSmall,
                    color = AppColors.Cyan,
                )
            }
            Spacer(Modifier.height(18.dp))
            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(164.dp),
            ) {
                val radius = 18.dp.toPx()
                drawRoundRect(
                    color = AppColors.Ink,
                    cornerRadius = CornerRadius(radius, radius),
                )
                val strokeColor = AppColors.Paper.copy(alpha = 0.14f)
                val lines = listOf(
                    0.14f to 0.52f,
                    0.22f to 0.34f,
                    0.48f to 0.42f,
                    0.56f to 0.66f,
                    0.74f to 0.58f,
                    0.82f to 0.38f,
                )
                lines.forEach { (y, fraction) ->
                    drawLine(
                        color = strokeColor,
                        start = Offset(size.width * 0.12f, size.height * y),
                        end = Offset(size.width * (0.12f + fraction), size.height * y),
                        strokeWidth = 6.dp.toPx(),
                        cap = StrokeCap.Round,
                    )
                }
                val top = size.height * band.startFraction
                val height = size.height * (band.endFraction - band.startFraction)
                drawRoundRect(
                    color = AppColors.Cyan.copy(alpha = 0.09f),
                    topLeft = Offset(3.dp.toPx(), top),
                    size = Size(size.width - 6.dp.toPx(), height),
                    cornerRadius = CornerRadius(12.dp.toPx()),
                )
                drawRoundRect(
                    color = AppColors.Cyan,
                    topLeft = Offset(3.dp.toPx(), top),
                    size = Size(size.width - 6.dp.toPx(), height),
                    cornerRadius = CornerRadius(12.dp.toPx()),
                    style = Stroke(width = 2.dp.toPx()),
                )
                drawLine(
                    color = AppColors.Cyan,
                    start = Offset(13.dp.toPx(), top + 7.dp.toPx()),
                    end = Offset(size.width - 13.dp.toPx(), top + 7.dp.toPx()),
                    strokeWidth = 2.dp.toPx(),
                    cap = StrokeCap.Round,
                )
            }
        }
    }
}

@Composable
private fun PermissionCard(granted: Boolean, onRequest: () -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth().clickable(enabled = !granted, onClick = onRequest),
        shape = RoundedCornerShape(16.dp),
        color = if (granted) AppColors.Success.copy(alpha = 0.09f) else AppColors.Violet.copy(alpha = 0.13f),
    ) {
        Row(
            modifier = Modifier.padding(15.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                Modifier.size(9.dp).clip(CircleShape)
                    .background(if (granted) AppColors.Success else AppColors.Violet),
            )
            Column(Modifier.padding(start = 11.dp).weight(1f)) {
                Text(
                    if (granted) "Overlay permission ready" else "Allow display over games",
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    if (granted) "Translations can appear above the active game."
                    else "Required for the click-through translation layer.",
                    color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.66f),
                    fontSize = 13.sp,
                )
            }
            if (!granted) {
                Text("GRANT", style = MaterialTheme.typography.labelSmall, color = AppColors.Violet)
            }
        }
    }
}

@Composable
private fun SectionCard(
    eyebrow: String,
    title: String,
    supporting: String? = null,
    content: @Composable () -> Unit,
) {
    Card(
        shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surface,
        ),
    ) {
        Column(Modifier.padding(16.dp)) {
            Text(eyebrow, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
            Text(title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.padding(top = 3.dp))
            if (supporting != null) {
                Text(
                    supporting,
                    color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.62f),
                    fontSize = 13.sp,
                    lineHeight = 18.sp,
                    modifier = Modifier.padding(top = 3.dp),
                )
            }
            Spacer(Modifier.height(13.dp))
            content()
        }
    }
}

@Composable
private fun ChoiceRow(
    options: List<String>,
    selectedIndex: Int,
    enabled: Boolean,
    onSelected: (Int) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(7.dp),
    ) {
        options.forEachIndexed { index, label ->
            val selected = index == selectedIndex
            Surface(
                modifier = Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(11.dp))
                    .clickable(enabled = enabled) { onSelected(index) },
                color = when {
                    selected -> MaterialTheme.colorScheme.primary
                    else -> MaterialTheme.colorScheme.onSurface.copy(alpha = 0.075f)
                },
                contentColor = if (selected) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurface,
                shape = RoundedCornerShape(11.dp),
            ) {
                Box(
                    modifier = Modifier.padding(horizontal = 5.dp, vertical = 11.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        label,
                        textAlign = TextAlign.Center,
                        fontSize = if (options.size > 3) 11.sp else 13.sp,
                        lineHeight = 14.sp,
                        fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                        color = if (!enabled) MaterialTheme.colorScheme.onSurface.copy(alpha = 0.34f) else Color.Unspecified,
                    )
                }
            }
        }
    }
}

@Composable
private fun SafetyNote() {
    Text(
        "OnScreenTL reads screen pixels only. It does not inject into games, automate input, or bypass protected content. Some games and streaming apps block screen capture.",
        color = MaterialTheme.colorScheme.onBackground.copy(alpha = 0.55f),
        fontSize = 12.sp,
        lineHeight = 17.sp,
        modifier = Modifier.padding(horizontal = 5.dp, vertical = 6.dp),
    )
}

@Composable
private fun ActionBar(
    running: Boolean,
    canStart: Boolean,
    onStart: () -> Unit,
    onStop: () -> Unit,
) {
    Surface(
        color = MaterialTheme.colorScheme.background.copy(alpha = 0.98f),
        shadowElevation = 12.dp,
    ) {
        Button(
            onClick = if (running) onStop else onStart,
            enabled = running || canStart,
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 18.dp, vertical = 12.dp)
                .height(54.dp),
            shape = RoundedCornerShape(15.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = if (running) AppColors.Stop else MaterialTheme.colorScheme.primary,
                contentColor = AppColors.Ink,
                disabledContainerColor = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.12f),
            ),
            contentPadding = PaddingValues(horizontal = 20.dp),
        ) {
            Text(
                when {
                    running -> "Stop live translation"
                    !canStart -> "Enter a DeepL key to start"
                    else -> "Start over game"
                },
                fontWeight = FontWeight.Black,
                letterSpacing = 0.2.sp,
            )
        }
    }
}
