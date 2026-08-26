# OnScreenTL

OnScreenTL is a Windows desktop prototype for translating Japanese or Chinese game text into English or Thai. It captures only the area you select, runs OCR when that area changes, caches repeated translations, and draws a click-through translated overlay over the game.

## Install

Requirements: Windows 10/11 and an internet connection for installation and translation. If 64-bit Python 3.12 is not installed, `Install.bat` installs it automatically through Windows Package Manager.

1. Double-click `Install.bat`.
2. Wait for the OCR packages to install. They are large, so the first installation takes several minutes.
3. Double-click `Start-OnScreenTL.bat`.

The first time each OCR language is used, PaddleOCR downloads its recognition models. Later starts reuse those models.

## Use

1. Choose the game language, then choose English or Thai as the translated language.
2. Click **+ Add area** above the area table, then drag around the part of the game to watch.
   A selector appears on every connected display; drag within the monitor containing the game text.
   Alternatively, click **Use game window**, choose a running game, and OnScreenTL will automatically use the full game window each time translation starts. Borderless-windowed mode is recommended.
   To create focused zones automatically, show the desired game screen and click **Detect areas**. OnScreenTL hides briefly, captures once, and uses local OCR to create up to eight editable suggestions. Existing areas are not replaced without confirmation.
3. While translation is stopped, every area remains visible as a dashed editor. Drag inside it to move it, drag its border or corners to resize it, then use **Save**, **Undo**, or **Remove** directly on the area.
4. Give each area a name and choose **Auto**, **Dialogue**, **Quest list**, **Menu / UI**, or **Paragraph / Chat**. Auto is recommended for most screens. Quest list creates one card for each quest title together with its objective and detail lines.
5. Open **Settings** to choose OCR quality for the active preset, translator, API keys, Roboflow model, scan intervals, grouping distance, and optional typewriter-text waiting. Keep OCR quality on **Fast** for live gameplay; each preset remembers its own quality. To let Roboflow refresh temporary game UI areas while translation is running, enable **Refresh temporary UI areas while translating** and choose the refresh interval. Each refresh uses Roboflow inference credits.
6. Choose a **Game glossary**. **General** uses only your shared terms, **Lord of Mysteries (LOTM)** adds the bundled English/Thai lore terms, and **Auto-detect game** watches the foreground window title and process name. Manual selection is recommended if the game exposes a generic window name.
7. Click **Start**. The dashed editors disappear and become click-through translation overlays; stopping restores the editors.

Click **Latest** while translation is running to edit the complete translated sentence. **Apply correction** updates the current overlay immediately and saves the exact sentence for the active game profile. Select or type a source term and preferred translation, then choose **Save glossary term** to override or add a reusable term in that profile. LOTM includes characters, core lore, pathways, Tarot honorifics, and common Sequence names for English and Thai; user-saved entries override bundled entries.

Click **Copy screen** to copy the selected game monitor with the current translations composited into the image. Paste it directly into chat or an image editor. By default, the live overlay is excluded from normal Windows capture so OCR receives the original game text instead of repeatedly reading its own translation.

Click **Training shot** or press `Ctrl+Shift+F12` while playing to save one clean, lossless gameplay screenshot for detector training. Turn on **Auto shots** to capture immediately and then every 5 seconds until you turn it off. OnScreenTL briefly hides its overlays before each capture and saves the PNG files directly in the project `image` folder. Auto shots starts off whenever the app is opened, and screenshots are never uploaded automatically.

To show the same live in-game translation in OBS **Display Capture**, open **Settings** and enable **Visible in OBS Display Capture / screen sharing**. OBS, screenshots, and screen-sharing apps can then see the translation overlay directly. Because OnScreenTL screen capture may also see the translation, this mode can slightly reduce OCR stability when translated text covers the original text.

Alternatively, click **OBS output** and add **Window Capture → OnScreenTL OBS Output** above the game source. Add a **Chroma Key** filter using green. This separate output stays captureable without exposing the in-game overlay to OnScreenTL OCR.

Shortcuts:

- `F8`: start or stop translation
- `F9`: add a new area
- `F10`: force an immediate scan
- `Ctrl+Shift+F12`: save one clean local training screenshot
- `F11`: switch to the next area preset
- `Ctrl+Shift+Up`: switch to the previous area preset
- `Ctrl+Shift+Down`: switch to the next area preset

The Google option needs no key and is suitable for testing, but it uses an unofficial public endpoint and may be rate-limited. For a more dependable setup, choose DeepL API and enter a DeepL API key.

The translation is drawn directly over the selected game area and may use a small margin around it for longer English or Thai text. A small click-through label at the top-left identifies the active preset while translation is running. The windows are forced above borderless-windowed games. Exclusive fullscreen can take control of the display above all desktop overlays, so use borderless-windowed mode when the overlay is not visible.

## Game compatibility and safety

OnScreenTL reads screen pixels only. It does not inject code, read game memory, automate input, or alter game files. Borderless-windowed mode usually captures more reliably than exclusive fullscreen. Some anti-cheat or protected-content systems may still prevent screen capture; do not try to bypass them.

OnScreenTL can watch multiple areas at once. Auto groups nearby text naturally, Dialogue combines an area into one box, Quest list groups each quest title with its detail lines, Menu / UI keeps labels separate, and Paragraph / Chat creates one box per visual text block. Grouping distance controls how readily Auto, Quest list, and Paragraph / Chat combine nearby lines.
Each area is scheduled independently. Dialogue areas use the faster dialogue interval, while mostly static menu areas use the menu interval. If processing falls behind, OnScreenTL keeps only the newest waiting screenshot for each area. Translation starts immediately by default; enable **Wait for typewriter dialogue to finish** only for games that reveal sentences one character at a time.

Use area presets to keep separate layouts for screens such as Main Menu UI, Store UI, and Skill Info UI. Switching presets, adding an area, or changing its mode while translation is running briefly restarts the processing worker and then resumes automatically.

## Development

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m onscreentl
```

### Hybrid game UI detection

Enter a **Roboflow key** and **Roboflow model** in Settings to enable learned area detection. **Detect areas** asks for confirmation before sending one captured game screenshot to the trained LOTM v4 detector. It accepts `dialogue`, `menu_ui`, `paragraph`, and `quest_list`, ignores the unreliable `auto_text` class, verifies learned boxes against local OCR, removes substantially overlapping boxes, and falls back to local PaddleOCR when hosted detection is unavailable or finds no reliable areas. Choosing **No** in the confirmation keeps that scan local.

Live UI detection is optional. When enabled, OnScreenTL sends the selected game screen to Roboflow at the configured interval and replaces only temporary learned areas. Areas you add or edit manually are fixed, stay in the active preset, and are never replaced—so a fixed Dialogue area remains available at all times. Temporary areas are shown in blue in the area table, update without reloading OCR or the translator, disappear when translation stops, and are not saved to the preset. Learned detections that duplicate a fixed area are discarded.

The evaluation tool sends one supplied screenshot to the same detector and saves an annotated image plus a JSON timing report.

```powershell
$env:ROBOFLOW_API_KEY = "your-key"
$env:PYTHONPATH = "src"
.runtime\python312\python.exe tools\evaluate_ui_detector.py game-screenshot.png
```

The default model is `lord-of-mysteries-ui-detector/4`. `ROBOFLOW_API_KEY` and `ROBOFLOW_UI_MODEL` environment variables override saved Settings values; the evaluation tool also accepts `--model`. The masked key field is stored locally in `%LOCALAPPDATA%\OnScreenTL\config.json` as plain configuration data, so never add that file or the key to Git.

Runtime settings, logs, and the translation cache are stored under `%LOCALAPPDATA%\OnScreenTL`.
