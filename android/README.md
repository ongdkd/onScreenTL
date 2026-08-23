# OnScreenTL for Android

The Android MVP runs beside the existing Windows application. It uses Android screen-sharing consent, bundled ML Kit Japanese/Chinese OCR, the same Google or DeepL translation choices, and a secure click-through overlay above games.

## Requirements

- Android 6.0 (API 23) or newer
- Android Studio Quail 2 / Android Gradle Plugin 9.2 or compatible command-line tools
- Android SDK Platform 36
- A physical phone is recommended; overlays and screen projection are awkward to validate in an emulator

## Build

From the repository root:

```powershell
cd android
.\gradlew.bat testDebugUnitTest assembleDebug
```

The debug APK is written to `android/app/build/outputs/apk/debug/app-debug.apk`.

## First run

1. Open OnScreenTL and select the game language, target language, scan band, and text grouping.
2. Tap **Allow display over games** and enable OnScreenTL in Android settings.
3. Tap **Start over game**, approve notifications if requested, then approve Android's screen-sharing prompt.
4. Return to the game. Translated labels appear in a click-through overlay.
5. Use the persistent notification to hide the overlay or stop translation.

Hold the phone in the orientation used by the game before starting. If the game rotates after capture begins, stop and start translation again so the capture surface is recreated at the new size.

## MVP boundaries

- One scan band is active at a time: top, middle, bottom, or full screen.
- OCR is local. Recognized text is sent only to the selected translation provider.
- Google translation uses the same unofficial public endpoint as the Windows prototype and may be rate-limited.
- DeepL uses the Free API endpoint and requires an API key stored in app-private preferences.
- Protected video or games may provide blank frames. The app does not attempt to bypass secure content or anti-cheat controls.
- The Android overlay is marked secure so it does not feed translated labels back into subsequent OCR frames.

## Structure

- `MainActivity.kt`: permission flow and screen-capture consent
- `ui/`: Compose control surface and design system
- `service/ScreenTranslationService.kt`: foreground capture/OCR/translation pipeline
- `overlay/`: click-through translated labels
- `data/`: settings and translation clients
- `model/`: shared mobile settings and capture-band geometry
