# OnScreenTL

OnScreenTL is a Windows desktop prototype for translating Japanese or Chinese game text into English. It captures only the area you select, runs OCR when that area changes, caches repeated translations, and draws a click-through English overlay over the game.

## Install

Requirements: Windows 10/11, 64-bit Python 3.12, and an internet connection for installation and translation.

1. Double-click `Install.bat`.
2. Wait for the OCR packages to install. They are large, so the first installation takes several minutes.
3. Double-click `Start-OnScreenTL.bat`.

The first time each OCR language is used, PaddleOCR downloads its recognition models. Later starts reuse those models.

## Use

1. Choose Japanese, Simplified Chinese, or Traditional Chinese.
2. Click **Add**, then drag around the part of the game to watch.
   A selector appears on every connected display; drag within the monitor containing the game text.
3. Give each area a name and choose **Dialogue** for subtitle boxes or **Menu / UI** for individual labels. Add more areas when needed.
4. Open **Settings** to choose OCR quality, translator, API key, and scan interval. Keep OCR quality on **Fast** for live gameplay.
5. Use **Preview** to confirm placement, then click **Start**.

Shortcuts:

- `F8`: start or stop translation
- `F9`: add a new area
- `F10`: force an immediate scan

The Google option needs no key and is suitable for testing, but it uses an unofficial public endpoint and may be rate-limited. For a more dependable setup, choose DeepL API and enter a DeepL API key.

The English translation is drawn directly over the selected game area. The window is click-through and is forced above borderless-windowed games. Exclusive fullscreen can take control of the display above all desktop overlays, so use borderless-windowed mode when the overlay is not visible.

## Game compatibility and safety

OnScreenTL reads screen pixels only. It does not inject code, read game memory, automate input, or alter game files. Borderless-windowed mode usually captures more reliably than exclusive fullscreen. Some anti-cheat or protected-content systems may still prevent screen capture; do not try to bypass them.

OnScreenTL can watch multiple areas at once. Use Dialogue mode for fixed text boxes and Menu / UI mode for menu regions containing individual labels.

## Development

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m onscreentl
```

Runtime settings, logs, and the translation cache are stored under `%LOCALAPPDATA%\OnScreenTL`.
