"""Responsive application settings dialog."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .config import AppConfig
from .ui_detection import DEFAULT_UI_MODEL


def _page() -> tuple[QScrollArea, QVBoxLayout]:
    scroll = QScrollArea()
    scroll.setObjectName("settingsScroll")
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    content = QWidget()
    content.setObjectName("scrollContent")
    layout = QVBoxLayout(content)
    layout.setContentsMargins(6, 12, 6, 6)
    layout.setSpacing(12)
    scroll.setWidget(content)
    return scroll, layout


def _card(layout: QVBoxLayout, heading: str, help_text: str) -> QFormLayout:
    frame = QFrame()
    frame.setObjectName("card")
    card_layout = QVBoxLayout(frame)
    card_layout.setContentsMargins(16, 14, 16, 16)
    card_layout.setSpacing(10)
    heading_label = QLabel(heading)
    heading_label.setObjectName("section")
    card_layout.addWidget(heading_label)
    help_label = QLabel(help_text)
    help_label.setObjectName("muted")
    help_label.setWordWrap(True)
    card_layout.addWidget(help_label)
    form = QFormLayout()
    form.setContentsMargins(0, 4, 0, 0)
    form.setHorizontalSpacing(22)
    form.setVerticalSpacing(11)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    card_layout.addLayout(form)
    layout.addWidget(frame)
    return form


class SettingsDialog(QDialog):
    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — OnScreenTL")
        self.setModal(True)
        self.setMinimumSize(540, 460)
        self.resize(720, 650)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        title = QLabel("Settings")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)
        description = QLabel(
            "Choose how OnScreenTL reads dialogue, translates text, and detects game UI."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        layout.addWidget(description)

        self.settings_tabs = QTabWidget()
        self.settings_tabs.setDocumentMode(True)
        layout.addWidget(self.settings_tabs, 1)
        translation_page, translation_layout = _page()
        dialogue_page, dialogue_layout = _page()
        detection_page, detection_layout = _page()
        display_page, display_layout = _page()
        self.settings_scroll = translation_page
        self.dialogue_scroll = dialogue_page
        self.detection_scroll = detection_page
        self.display_scroll = display_page
        self.settings_tabs.addTab(translation_page, "Translation")
        self.settings_tabs.addTab(dialogue_page, "Dialogue")
        self.settings_tabs.addTab(detection_page, "Detection")
        self.settings_tabs.addTab(display_page, "Display")

        ocr_form = _card(
            translation_layout,
            "Screen recognition",
            "OCR quality belongs to the active area preset. Fast is recommended during gameplay.",
        )
        translator_form = _card(
            translation_layout,
            "Translation service",
            "Google is keyless. DeepL requires an API key and may give more natural text.",
        )
        dialogue_form = _card(
            dialogue_layout,
            "Spoken dialogue",
            "Select one dialogue text source. Game-area OCR remains available as fallback.",
        )
        detection_form = _card(
            detection_layout,
            "Learned UI detection",
            "Roboflow can find temporary dialogue, quest, and menu areas. Fixed areas are never replaced.",
        )
        display_form = _card(
            display_layout,
            "Capture and streaming",
            "Control whether other capture programs can see translation overlays.",
        )

        self.speed_combo = QComboBox()
        self.speed_combo.addItem("Fast — best for real-time play", "fast")
        self.speed_combo.addItem("Balanced — clearer small text", "balanced")
        self.speed_combo.addItem("Accurate — slower", "accurate")
        self.translator_combo = QComboBox()
        self.translator_combo.addItem("Google (no API key, experimental)", "google")
        self.translator_combo.addItem("DeepL API", "deepl")
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("Required only for DeepL")
        self.roboflow_api_key_edit = QLineEdit()
        self.roboflow_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.roboflow_api_key_edit.setPlaceholderText(
            "Optional — enables learned Detect areas"
        )
        self.roboflow_model_edit = QLineEdit()
        self.roboflow_model_edit.setPlaceholderText(DEFAULT_UI_MODEL)
        self.automatic_ui_detection_checkbox = QCheckBox("Refresh temporary areas")
        self.automatic_ui_detection_checkbox.setChecked(
            config.automatic_ui_detection_enabled
        )
        self.automatic_ui_detection_checkbox.setToolTip(
            "Periodically send the selected game screen to Roboflow. Fixed areas "
            "remain unchanged. This uses Roboflow inference credits."
        )
        self.automatic_ui_detection_interval_spin = QSpinBox()
        self.automatic_ui_detection_interval_spin.setRange(10, 300)
        self.automatic_ui_detection_interval_spin.setSuffix(" sec")
        self.automatic_ui_detection_interval_spin.setValue(
            config.automatic_ui_detection_interval_seconds
        )
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(150, 5000)
        self.interval_spin.setSingleStep(50)
        self.interval_spin.setSuffix(" ms")
        self.ui_interval_spin = QSpinBox()
        self.ui_interval_spin.setRange(150, 5000)
        self.ui_interval_spin.setSingleStep(50)
        self.ui_interval_spin.setSuffix(" ms")

        grouping_widget = QWidget()
        grouping_layout = QHBoxLayout(grouping_widget)
        grouping_layout.setContentsMargins(0, 0, 0, 0)
        grouping_layout.setSpacing(10)
        self.grouping_slider = QSlider(Qt.Orientation.Horizontal)
        self.grouping_slider.setRange(0, 100)
        self.grouping_slider.setSingleStep(5)
        self.grouping_slider.setPageStep(10)
        self.grouping_slider.setValue(config.grouping_distance)
        self.grouping_slider.setToolTip(
            "Tight creates more boxes; Loose combines lines across larger gaps"
        )
        self.grouping_value_label = QLabel(
            self._grouping_label(config.grouping_distance)
        )
        self.grouping_value_label.setObjectName("opacityValue")
        self.grouping_value_label.setMinimumWidth(78)
        self.grouping_value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        grouping_layout.addWidget(self.grouping_slider, 1)
        grouping_layout.addWidget(self.grouping_value_label)

        self.ignore_blue_names_checkbox = QCheckBox("Ignore blue/cyan names")
        self.ignore_blue_names_checkbox.setChecked(config.ignore_blue_names)
        self.ignore_blue_names_checkbox.setToolTip(
            "Skip OCR text whose detected glyphs are predominantly blue or cyan"
        )
        self.wait_for_text_settle_checkbox = QCheckBox("Wait for typewriter text")
        self.wait_for_text_settle_checkbox.setChecked(config.wait_for_text_settle)
        self.wait_for_text_settle_checkbox.setToolTip(
            "Reduce partial translations in games that reveal dialogue one character "
            "at a time. This can delay a new line by up to 1.5 seconds."
        )

        self.dialogue_source_combo = QComboBox()
        self.dialogue_source_combo.addItem(
            "Direct WASAPI + Whisper — recommended",
            "whisper",
        )
        self.dialogue_source_combo.addItem(
            "Windows Live Captions — visible panel required",
            "windows",
        )
        self.dialogue_source_combo.addItem("Screen OCR only", "ocr")
        self._select_data(self.dialogue_source_combo, config.dialogue_source)
        self.dialogue_source_note = QLabel()
        self.dialogue_source_note.setObjectName("muted")
        self.dialogue_source_note.setWordWrap(True)
        self.voice_model_combo = QComboBox()
        self.voice_model_combo.addItem("Tiny — lightest", "tiny")
        self.voice_model_combo.addItem("Base — balanced", "base")
        self.voice_model_combo.addItem("Small — clearer, heavier", "small")
        self._select_data(self.voice_model_combo, config.voice_model)
        self.capture_visible_checkbox = QCheckBox("Show overlay in screen capture")
        self.capture_visible_checkbox.setChecked(config.overlay_capture_visible)
        self.capture_visible_checkbox.setToolTip(
            "Allow Display Capture, screenshots, and screen sharing to see the "
            "translation overlay. This may reduce OCR stability."
        )

        self._select_data(self.speed_combo, config.ocr_profile)
        self._select_data(self.translator_combo, config.translator)
        self.api_key_edit.setText(config.deepl_api_key)
        self.roboflow_api_key_edit.setText(config.roboflow_api_key)
        self.roboflow_model_edit.setText(config.roboflow_model)
        self.interval_spin.setValue(config.scan_interval_ms)
        self.ui_interval_spin.setValue(config.ui_scan_interval_ms)

        ocr_form.addRow("Quality for this preset", self.speed_combo)
        ocr_form.addRow("Dialogue scan", self.interval_spin)
        ocr_form.addRow("Menu / UI scan", self.ui_interval_spin)
        ocr_form.addRow("Grouping distance", grouping_widget)
        ocr_form.addRow("Typewriter dialogue", self.wait_for_text_settle_checkbox)
        ocr_form.addRow("Name filtering", self.ignore_blue_names_checkbox)
        translator_form.addRow("Provider", self.translator_combo)
        translator_form.addRow("DeepL API key", self.api_key_edit)
        translation_layout.addStretch()
        dialogue_form.addRow("Dialogue source", self.dialogue_source_combo)
        dialogue_form.addRow("", self.dialogue_source_note)
        self.voice_model_label = QLabel("Whisper model")
        dialogue_form.addRow(self.voice_model_label, self.voice_model_combo)
        dialogue_layout.addStretch()
        detection_form.addRow("Roboflow API key", self.roboflow_api_key_edit)
        detection_form.addRow("Model", self.roboflow_model_edit)
        detection_form.addRow("Automatic refresh", self.automatic_ui_detection_checkbox)
        detection_form.addRow(
            "Detection refresh",
            self.automatic_ui_detection_interval_spin,
        )
        detection_layout.addStretch()
        display_form.addRow("Translation overlay", self.capture_visible_checkbox)
        display_layout.addStretch()

        note = QLabel(
            "Changes apply after Save. Dialogue and menu OCR remain active when a "
            "speech source is unavailable."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.settings_buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.settings_buttons.accepted.connect(self.accept)
        self.settings_buttons.rejected.connect(self.reject)
        layout.addWidget(self.settings_buttons)

        self.translator_combo.currentIndexChanged.connect(self._provider_changed)
        self.dialogue_source_combo.currentIndexChanged.connect(
            self._dialogue_source_changed
        )
        self.grouping_slider.valueChanged.connect(
            lambda value: self.grouping_value_label.setText(
                self._grouping_label(value)
            )
        )
        self._provider_changed()
        self._dialogue_source_changed()

    def apply_to(self, config: AppConfig) -> None:
        config.ocr_profile = str(self.speed_combo.currentData() or "fast")
        config.translator = str(self.translator_combo.currentData() or "google")
        config.deepl_api_key = self.api_key_edit.text().strip()
        config.scan_interval_ms = self.interval_spin.value()
        config.roboflow_api_key = self.roboflow_api_key_edit.text().strip()
        config.roboflow_model = self.roboflow_model_edit.text().strip() or DEFAULT_UI_MODEL
        config.automatic_ui_detection_enabled = (
            self.automatic_ui_detection_checkbox.isChecked()
        )
        config.automatic_ui_detection_interval_seconds = (
            self.automatic_ui_detection_interval_spin.value()
        )
        config.ui_scan_interval_ms = self.ui_interval_spin.value()
        config.grouping_distance = self.grouping_slider.value()
        config.ignore_blue_names = self.ignore_blue_names_checkbox.isChecked()
        config.wait_for_text_settle = self.wait_for_text_settle_checkbox.isChecked()
        config.dialogue_source = str(
            self.dialogue_source_combo.currentData() or "whisper"
        )
        config.voice_model = str(self.voice_model_combo.currentData() or "base")
        config.overlay_capture_visible = self.capture_visible_checkbox.isChecked()

    def _provider_changed(self) -> None:
        self.api_key_edit.setEnabled(self.translator_combo.currentData() == "deepl")

    def _dialogue_source_changed(self) -> None:
        source = str(self.dialogue_source_combo.currentData() or "whisper")
        whisper_enabled = source == "whisper"
        self.voice_model_label.setEnabled(whisper_enabled)
        self.voice_model_combo.setEnabled(whisper_enabled)
        if source == "windows":
            self.dialogue_source_note.setText(
                "Press Win+Ctrl+L, select the game language, and keep the caption "
                "panel visible. A future direct WASAPI source will remove this panel."
            )
        elif source == "whisper":
            self.dialogue_source_note.setText(
                "Captures the default speaker directly through Windows WASAPI and "
                "transcribes locally. No Windows caption panel is needed."
            )
        else:
            self.dialogue_source_note.setText(
                "No audio is read. Dialogue is translated only from visible text "
                "inside Dialogue areas."
            )

    @staticmethod
    def _grouping_label(value: int) -> str:
        if value < 35:
            return f"Tight ({value})"
        if value > 65:
            return f"Loose ({value})"
        return f"Normal ({value})"

    @staticmethod
    def _select_data(combo: QComboBox, value: object) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)
