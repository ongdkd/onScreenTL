from __future__ import annotations

import os
from dataclasses import replace

from PySide6.QtCore import QRect, QTimer, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QGuiApplication,
    QPainter,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .area_editor import AreaEditor, RegionSelector, capture_region_from_display_rect
from .area_controller import (
    AreaDetectionController,
    merge_fixed_and_automatic_zones as _merge_fixed_and_automatic_zones,
    zones_substantially_overlap as _zones_substantially_overlap,
)
from .config import AppConfig
from .detection_workers import (
    AreaDetectionWorker,
    AutomaticAreaDetectionWorker,
    TrainingCaptureWorker,
    _zone_signatures,
)
from .game_detection import GameWindow, find_game_window, list_game_windows
from .glossaries import GLOSSARY_PROFILE_CHOICES
from .models import CaptureRegion, OverlayLine, TranslationZone
from .monitor_dialogs import LatestTranslationDialog, LiveCaptionDialog
from .overlay_widgets import ObsTranslationOutput, PresetIndicator, TranslationOverlay
from .settings_dialog import SettingsDialog
from .translation import TranslationCache
from .training_capture import (
    project_training_screenshot_directory,
    save_training_screenshot,
)
from .ui_detection import DEFAULT_UI_MODEL
from .worker import TranslationWorker


LANGUAGES = (
    ("Japanese", "japan"),
    ("Chinese (Simplified)", "ch"),
    ("Chinese (Traditional)", "chinese_cht"),
)

TARGET_LANGUAGES = (
    ("English", "en"),
    ("Thai", "th"),
)

MODE_CHOICES = (
    ("Auto", "auto"),
    ("Dialogue", "dialogue"),
    ("Quest list", "quest"),
    ("Menu / UI", "ui"),
    ("Paragraph / Chat", "paragraph"),
)



class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.worker: TranslationWorker | None = None
        self.area_detection_worker: AreaDetectionWorker | None = None
        self.automatic_area_detection_worker: (
            AutomaticAreaDetectionWorker | None
        ) = None
        self._automatic_detection_restart_requested = False
        self.training_capture_worker: TrainingCaptureWorker | None = None
        self._training_capture_is_automatic = False
        self._area_detection_was_visible = False
        self._training_capture_main_was_active = False
        self._training_capture_overlay_states: list[
            tuple[TranslationOverlay, bool]
        ] = []
        self._training_capture_visible_indicators: list[PresetIndicator] = []
        self._training_capture_visible_editors: list[AreaEditor] = []
        self._training_capture_obs_was_visible = False
        self._stopping = False
        self._selection_after_stop_requested = False
        self._selection_after_stop_index: int | None = None
        self._resume_after_selection = False
        self._restart_after_stop = False
        self.selectors: list[RegionSelector] = []
        self.overlays: list[TranslationOverlay] = []
        self.area_editors: list[AreaEditor] = []
        self.preset_indicators: list[PresetIndicator] = []
        self.obs_output: ObsTranslationOutput | None = None
        self._pending_replace_index: int | None = None
        self._opacity_save_timer = QTimer(self)
        self._opacity_save_timer.setSingleShot(True)
        self._opacity_save_timer.setInterval(250)
        self._opacity_save_timer.timeout.connect(self.config.save)
        self._auto_training_capture_timer = QTimer(self)
        self._auto_training_capture_timer.setSingleShot(True)
        self._auto_training_capture_timer.setInterval(5000)
        self._auto_training_capture_timer.timeout.connect(
            self._capture_automatic_training_screenshot
        )
        self.latest_translation = ""
        self._latest_zone_index = -1
        self._latest_source = ""
        self._latest_translated = ""
        self._latest_lines: list[OverlayLine] = []
        self._latest_dialog: LatestTranslationDialog | None = None
        self._live_caption_dialog: LiveCaptionDialog | None = None
        self._dialogue_status_message = self._dialogue_source_instruction()
        self.area_detection_controller = AreaDetectionController()
        self._active_glossary_profile = (
            "general"
            if self.config.glossary_profile == "auto"
            else self.config.glossary_profile
        )
        self.setWindowTitle("OnScreenTL")
        self.setMinimumSize(700, 460)
        self.resize(780, 560)
        self._build_ui()
        self._load_config_into_ui()
        self._refresh_zone_list()
        self._rebuild_overlays()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("centralwidget")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title_stack = QVBoxLayout()
        title_stack.setSpacing(2)
        title = QLabel("OnScreenTL")
        title.setObjectName("title")
        title_stack.addWidget(title)
        subtitle = QLabel("WASAPI voice for dialogue  •  OCR for every screen")
        subtitle.setObjectName("muted")
        title_stack.addWidget(subtitle)
        header.addLayout(title_stack)
        header.addStretch()
        self.live_monitor_button = QPushButton("Live monitor")
        self.live_monitor_button.setToolTip(
            "Monitor incoming Voice and OCR captions with their translations"
        )
        self.latest_button = QPushButton("Latest")
        self.latest_button.setEnabled(False)
        self.copy_screen_button = QPushButton("Copy screen")
        self.copy_screen_button.setToolTip(
            "Copy the selected game monitor with current translations included"
        )
        self.obs_output_button = QPushButton("OBS output")
        self.obs_output_button.setCheckable(True)
        self.obs_output_button.setToolTip(
            "Open a chroma-key translation window for OBS Window Capture"
        )
        self.settings_button = QPushButton("Settings")
        self.training_capture_button = QPushButton("Training shot")
        self.training_capture_button.setToolTip(
            "Save one clean game screenshot locally (Ctrl+Shift+F12)"
        )
        self.tools_toggle_button = QPushButton("Tools ▾")
        self.tools_toggle_button.setCheckable(True)
        self.tools_toggle_button.setToolTip(
            "Show the live monitor, screenshots, OBS, history, and training tools"
        )
        header.addWidget(self.tools_toggle_button)
        header.addWidget(self.settings_button)
        layout.addLayout(header)

        self.content_scroll = QScrollArea()
        self.content_scroll.setObjectName("contentScroll")
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.content_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.content_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        scroll_content = QWidget()
        scroll_content.setObjectName("scrollContent")
        body_layout = QVBoxLayout(scroll_content)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(12)
        self.content_scroll.setWidget(scroll_content)
        layout.addWidget(self.content_scroll, 1)

        self.tools_panel = QFrame()
        self.tools_panel.setObjectName("utilityPanel")
        tools_grid = QGridLayout(self.tools_panel)
        tools_grid.setContentsMargins(10, 8, 10, 8)
        tools_grid.setSpacing(8)
        tools_grid.addWidget(self.live_monitor_button, 0, 0)
        tools_grid.addWidget(self.latest_button, 0, 1)
        tools_grid.addWidget(self.copy_screen_button, 0, 2)
        tools_grid.addWidget(self.obs_output_button, 1, 0)
        tools_grid.addWidget(self.training_capture_button, 1, 1)
        self.auto_training_capture_button = QPushButton("Auto shots: Off")
        self.auto_training_capture_button.setCheckable(True)
        self.auto_training_capture_button.setToolTip(
            "Save a clean detector-training screenshot every 5 seconds in the "
            "project image folder"
        )
        tools_grid.addWidget(self.auto_training_capture_button, 1, 2)
        for column in range(3):
            tools_grid.setColumnStretch(column, 1)
        self.tools_panel.hide()
        body_layout.addWidget(self.tools_panel)

        self.zone_card = QFrame()
        self.zone_card.setObjectName("card")
        zone_layout = QVBoxLayout(self.zone_card)
        zone_layout.setContentsMargins(16, 14, 16, 14)
        zone_layout.setSpacing(9)
        zone_header = QHBoxLayout()
        zone_header.addWidget(self._section("Translation areas"))
        zone_header.addStretch()
        self.select_button = QPushButton("+ Add area")
        self.select_button.setToolTip("Draw a new translation area on any display")
        self.detect_areas_button = QPushButton("Detect areas")
        self.detect_areas_button.setToolTip(
            "Capture once and suggest local OCR-based translation areas"
        )
        self.auto_game_button = QPushButton("Use game window")
        self.auto_game_button.setToolTip(
            "Choose a running game and automatically translate its whole window"
        )
        self.area_tools_button = QPushButton("Find areas ▾")
        self.area_tools_button.setCheckable(True)
        self.area_tools_button.setToolTip(
            "Show automatic game-window and learned area detection"
        )
        zone_header.addWidget(self.area_tools_button)
        zone_header.addWidget(self.select_button)
        zone_layout.addLayout(zone_header)
        self.zone_hint = QLabel(
            "While stopped, drag the dashed areas to move them or drag an edge to resize."
        )
        self.zone_hint.setObjectName("muted")
        self.zone_hint.setWordWrap(True)
        zone_layout.addWidget(self.zone_hint)

        self.area_tools_panel = QFrame()
        self.area_tools_panel.setObjectName("utilityPanel")
        area_tools_row = QHBoxLayout(self.area_tools_panel)
        area_tools_row.setContentsMargins(10, 8, 10, 8)
        area_tools_row.addWidget(self.auto_game_button)
        area_tools_row.addWidget(self.detect_areas_button)
        area_tools_row.addStretch()
        self.area_tools_panel.hide()
        zone_layout.addWidget(self.area_tools_panel)

        preset_row = QHBoxLayout()
        preset_label = QLabel("Area preset")
        preset_label.setObjectName("fieldLabel")
        self.preset_combo = QComboBox()
        self.new_preset_button = QPushButton("New")
        self.rename_preset_button = QPushButton("Rename")
        self.delete_preset_button = QPushButton("Delete")
        self.preset_tools_button = QPushButton("Manage ▾")
        self.preset_tools_button.setCheckable(True)
        preset_row.addWidget(preset_label)
        preset_row.addWidget(self.preset_combo, 1)
        preset_row.addWidget(self.preset_tools_button)
        zone_layout.addLayout(preset_row)

        self.preset_tools_panel = QFrame()
        self.preset_tools_panel.setObjectName("utilityPanel")
        preset_tools_row = QHBoxLayout(self.preset_tools_panel)
        preset_tools_row.setContentsMargins(10, 8, 10, 8)
        preset_tools_row.addStretch()
        preset_tools_row.addWidget(self.new_preset_button)
        preset_tools_row.addWidget(self.rename_preset_button)
        preset_tools_row.addWidget(self.delete_preset_button)
        self.preset_tools_panel.hide()
        zone_layout.addWidget(self.preset_tools_panel)

        language_grid = QGridLayout()
        language_grid.setHorizontalSpacing(10)
        language_grid.setVerticalSpacing(4)
        language_label = QLabel("Game language")
        language_label.setObjectName("fieldLabel")
        self.language_combo = QComboBox()
        for label, value in LANGUAGES:
            self.language_combo.addItem(label, value)
        language_arrow = QLabel("→")
        language_arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        target_language_label = QLabel("Translated language")
        target_language_label.setObjectName("fieldLabel")
        self.target_language_combo = QComboBox()
        for label, value in TARGET_LANGUAGES:
            self.target_language_combo.addItem(label, value)
        language_grid.addWidget(language_label, 0, 0)
        language_grid.addWidget(target_language_label, 0, 2)
        language_grid.addWidget(self.language_combo, 1, 0)
        language_grid.addWidget(language_arrow, 1, 1)
        language_grid.addWidget(self.target_language_combo, 1, 2)
        language_grid.setColumnStretch(0, 1)
        language_grid.setColumnStretch(2, 1)
        zone_layout.addLayout(language_grid)

        glossary_row = QHBoxLayout()
        glossary_label = QLabel("Game glossary")
        glossary_label.setObjectName("fieldLabel")
        self.glossary_profile_combo = QComboBox()
        for label, value in GLOSSARY_PROFILE_CHOICES:
            self.glossary_profile_combo.addItem(label, value)
        self.glossary_profile_combo.setToolTip(
            "Choose a game glossary manually or detect it from the foreground "
            "window title and process name"
        )
        self.glossary_status_label = QLabel("General")
        self.glossary_status_label.setObjectName("muted")
        self.glossary_status_label.setMinimumWidth(112)
        glossary_row.addWidget(glossary_label)
        glossary_row.addWidget(self.glossary_profile_combo, 1)
        glossary_row.addWidget(self.glossary_status_label)
        zone_layout.addLayout(glossary_row)

        self.zone_table = QTableWidget(0, 4)
        self.zone_table.setObjectName("zoneTable")
        self.zone_table.setHorizontalHeaderLabels(("On", "Area name", "Mode", "Size"))
        self.zone_table.horizontalHeaderItem(0).setToolTip(
            "Enable or disable this area, including while translation is running"
        )
        self.zone_table.horizontalHeaderItem(1).setToolTip("Double-click an area name to edit it")
        self.zone_table.verticalHeader().hide()
        self.zone_table.setShowGrid(False)
        self.zone_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.zone_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.zone_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.zone_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.zone_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.zone_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.zone_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.zone_table.setColumnWidth(0, 44)
        self.zone_table.setColumnWidth(2, 170)
        self.zone_table.setMinimumHeight(175)
        zone_layout.addWidget(self.zone_table, 1)

        self.opacity_control = QFrame()
        self.opacity_control.setObjectName("liveControl")
        opacity_row = QHBoxLayout(self.opacity_control)
        opacity_row.setContentsMargins(11, 7, 11, 7)
        opacity_row.setSpacing(10)
        opacity_label = QLabel("Text background")
        opacity_label.setObjectName("fieldLabel")
        self.overlay_enabled_checkbox = QCheckBox("Show translation")
        self.overlay_enabled_checkbox.setChecked(self.config.overlay_enabled)
        self.overlay_enabled_checkbox.setToolTip(
            "Hide or restore translation overlays. While stopped, this also "
            "controls the area previews."
        )
        self.live_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.live_opacity_slider.setRange(0, 80)
        self.live_opacity_slider.setSingleStep(1)
        self.live_opacity_slider.setPageStep(5)
        self.live_opacity_slider.setValue(self.config.overlay_background_opacity)
        self.live_opacity_slider.setToolTip(
            "Adjust overlay background while translation is running. Set 0% for text only."
        )
        self.live_opacity_value = QLabel(f"{self.live_opacity_slider.value()}%")
        self.live_opacity_value.setObjectName("opacityValue")
        self.live_opacity_value.setMinimumWidth(38)
        self.live_opacity_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        opacity_row.addWidget(self.overlay_enabled_checkbox)
        opacity_row.addSpacing(7)
        opacity_row.addWidget(opacity_label)
        opacity_row.addWidget(self.live_opacity_slider, 1)
        opacity_row.addWidget(self.live_opacity_value)
        zone_layout.addWidget(self.opacity_control)
        body_layout.addWidget(self.zone_card, 1)

        run_buttons = QHBoxLayout()
        self.start_button = QPushButton("Start translating")
        self.start_button.setObjectName("primary")
        self.stop_button = QPushButton("Stop translating")
        self.stop_button.setObjectName("danger")
        self.stop_button.setEnabled(False)
        self.stop_button.hide()
        run_buttons.addWidget(self.start_button, 1)
        run_buttons.addWidget(self.stop_button, 1)
        layout.addLayout(run_buttons)

        self.status_label = QLabel("Ready", root)
        self.status_label.setObjectName("status")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        help_label = QLabel(
            "F8 start/stop  •  F9 add area  •  F10 scan  •  Ctrl+Shift+↑/↓ presets"
        )
        help_label.setObjectName("muted")
        help_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(help_label)

        self.setCentralWidget(root)
        self.select_button.clicked.connect(self.select_region)
        self.detect_areas_button.clicked.connect(self.detect_areas)
        self.auto_game_button.clicked.connect(self.select_game_window)
        self.start_button.clicked.connect(self.start_translation)
        self.stop_button.clicked.connect(self.stop_translation)
        self.settings_button.clicked.connect(self.open_settings)
        self.copy_screen_button.clicked.connect(self.copy_screen_with_translations)
        self.training_capture_button.clicked.connect(
            lambda: self.capture_training_screenshot(automatic=False)
        )
        self.auto_training_capture_button.toggled.connect(
            self.toggle_automatic_training_capture
        )
        self.obs_output_button.toggled.connect(self.toggle_obs_output)
        self.live_monitor_button.clicked.connect(self.show_live_caption_monitor)
        self.latest_button.clicked.connect(self.show_latest_translation)
        self.zone_table.currentCellChanged.connect(
            lambda row, _column, _old_row, _old_column: self._zone_selection_changed(row)
        )
        self.zone_table.itemChanged.connect(self._zone_item_changed)
        self.overlay_enabled_checkbox.toggled.connect(self._overlay_visibility_changed)
        self.live_opacity_slider.valueChanged.connect(self._overlay_opacity_changed)
        self.glossary_profile_combo.currentIndexChanged.connect(
            self._glossary_profile_selection_changed
        )
        self.preset_combo.currentIndexChanged.connect(self._preset_changed)
        self.new_preset_button.clicked.connect(self._create_preset)
        self.rename_preset_button.clicked.connect(self._rename_preset)
        self.delete_preset_button.clicked.connect(self._delete_preset)
        self.tools_toggle_button.toggled.connect(
            lambda visible: self._toggle_drawer(
                self.tools_toggle_button, self.tools_panel, visible, "Tools"
            )
        )
        self.area_tools_button.toggled.connect(
            lambda visible: self._toggle_drawer(
                self.area_tools_button,
                self.area_tools_panel,
                visible,
                "Find areas",
            )
        )
        self.preset_tools_button.toggled.connect(
            lambda visible: self._toggle_drawer(
                self.preset_tools_button,
                self.preset_tools_panel,
                visible,
                "Manage",
            )
        )

    @staticmethod
    def _toggle_drawer(
        button: QPushButton,
        panel: QWidget,
        visible: bool,
        label: str,
    ) -> None:
        panel.setVisible(visible)
        button.setText(f"{label} {'▴' if visible else '▾'}")

    def _collapse_drawers(self) -> None:
        for button in (
            self.tools_toggle_button,
            self.area_tools_button,
            self.preset_tools_button,
        ):
            button.setChecked(False)

    @staticmethod
    def _section(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("section")
        return label

    def _load_config_into_ui(self) -> None:
        self._select_data(self.language_combo, self.config.source_language)
        self._select_data(self.target_language_combo, self.config.target_language)
        self._select_data(self.glossary_profile_combo, self.config.glossary_profile)
        self._update_glossary_status()
        self._refresh_preset_combo()
        self.live_opacity_slider.blockSignals(True)
        self.live_opacity_slider.setValue(self.config.overlay_background_opacity)
        self.live_opacity_slider.blockSignals(False)
        self.live_opacity_value.setText(f"{self.config.overlay_background_opacity}%")
        self.overlay_enabled_checkbox.blockSignals(True)
        self.overlay_enabled_checkbox.setChecked(self.config.overlay_enabled)
        self.overlay_enabled_checkbox.blockSignals(False)

    def _refresh_preset_combo(self) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItems(self.config.preset_names())
        index = self.preset_combo.findText(self.config.active_preset)
        self.preset_combo.setCurrentIndex(max(0, index))
        self.preset_combo.blockSignals(False)
        self.delete_preset_button.setEnabled(
            self.worker is None and len(self.config.preset_names()) > 1
        )

    def _preset_changed(self) -> None:
        name = self.preset_combo.currentText()
        if not name or name == self.config.active_preset:
            return
        self._save_all_area_editor_changes()
        if self.config.switch_preset(name):
            self.config.save()
            self._refresh_zone_list()
            self._rebuild_overlays()
            if self.worker is not None:
                self._show_preset_indicators()
                self._restart_after_stop = True
                self.stop_translation()
            self.status_label.setText(f"Preset: {self.config.active_preset}")

    def _create_preset(self) -> None:
        if self.worker is not None:
            return
        suggestion = f"Preset {len(self.config.preset_names()) + 1}"
        name, accepted = QInputDialog.getText(
            self,
            "New area preset",
            "Preset name:",
            text=suggestion,
        )
        if not accepted:
            return
        if not self.config.create_preset(name):
            QMessageBox.information(
                self, "Preset not created", "Enter a unique preset name."
            )
            return
        self.config.save()
        self._refresh_preset_combo()
        self._refresh_zone_list()
        self._rebuild_overlays()

    def _rename_preset(self) -> None:
        if self.worker is not None:
            return
        name, accepted = QInputDialog.getText(
            self,
            "Rename area preset",
            "Preset name:",
            text=self.config.active_preset,
        )
        if not accepted:
            return
        if not self.config.rename_active_preset(name):
            QMessageBox.information(
                self, "Preset not renamed", "Enter a unique preset name."
            )
            return
        self.config.save()
        self._refresh_preset_combo()

    def _delete_preset(self) -> None:
        if self.worker is not None or len(self.config.preset_names()) <= 1:
            return
        answer = QMessageBox.question(
            self,
            "Delete area preset",
            f'Delete "{self.config.active_preset}" and all of its saved areas?',
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.config.delete_active_preset():
            self.config.save()
            self._refresh_preset_combo()
            self._refresh_zone_list()
            self._rebuild_overlays()

    def open_settings(self) -> None:
        if self.worker is not None:
            return
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            dialog.apply_to(self.config)
            self.config.save()
            self._rebuild_overlays()
            provider = "DeepL" if self.config.translator == "deepl" else "Google"
            quality = self.config.ocr_profile.capitalize()
            dialogue_source = {
                "windows": "Windows captions",
                "whisper": "local Whisper",
                "ocr": "screen OCR",
            }.get(self.config.dialogue_source, "screen OCR")
            self._dialogue_status_message = self._dialogue_source_instruction()
            if self._live_caption_dialog is not None:
                self._live_caption_dialog.set_source_status(
                    self._dialogue_status_message
                )
            self.status_label.setText(
                f"Settings saved — {quality} OCR, {provider}, {dialogue_source}."
            )

    def toggle_obs_output(self, enabled: bool) -> None:
        if not enabled:
            if self.obs_output is not None:
                output = self.obs_output
                self.obs_output = None
                output.close()
            self.status_label.setText("OBS output closed.")
            return
        if not self.config.zones:
            self.obs_output_button.blockSignals(True)
            self.obs_output_button.setChecked(False)
            self.obs_output_button.blockSignals(False)
            self.status_label.setText("Add a translation area before opening OBS output.")
            return
        if self.obs_output is None:
            self.obs_output = ObsTranslationOutput()
            self.obs_output.closed.connect(self._obs_output_closed)
        self._refresh_obs_output()
        self.obs_output.show()
        self.obs_output.raise_()
        self.status_label.setText(
            "OBS output ready — add Window Capture, then apply a green Chroma Key."
        )

    def _obs_output_closed(self) -> None:
        self.obs_output = None
        self.obs_output_button.blockSignals(True)
        self.obs_output_button.setChecked(False)
        self.obs_output_button.blockSignals(False)

    def _refresh_obs_output(self) -> None:
        if self.obs_output is None or not self.config.zones:
            return
        selected = self.zone_table.currentRow()
        if not 0 <= selected < len(self.config.zones):
            selected = 0
        monitor_index = self.config.zones[selected].region.monitor_index
        self.obs_output.configure(self.config.zones, self.overlays, monitor_index)

    def copy_screen_with_translations(self) -> None:
        if not self.config.zones:
            self.status_label.setText("Add a translation area before copying the screen.")
            return
        selected = self.zone_table.currentRow()
        if not 0 <= selected < len(self.config.zones):
            selected = 0
        monitor_index = self.config.zones[selected].region.monitor_index
        screens = list(QGuiApplication.screens())
        if not 0 <= monitor_index < len(screens):
            self.status_label.setText("The selected display is no longer connected.")
            return
        screen = screens[monitor_index]
        screenshot = screen.grabWindow(0)
        if screenshot.isNull():
            self.status_label.setText("Windows could not capture the selected display.")
            return

        painter = QPainter(screenshot)
        origin = screen.geometry().topLeft()
        for zone, overlay in zip(self.config.zones, self.overlays):
            if (
                zone.region.monitor_index != monitor_index
                or not zone.enabled
                or not overlay._display_enabled
                or not overlay._cards
            ):
                continue
            painter.drawPixmap(overlay.geometry().topLeft() - origin, overlay.grab())
        painter.end()
        QGuiApplication.clipboard().setPixmap(screenshot)
        self.status_label.setText(
            "Screen copied with translations — paste it into chat or an image editor."
        )

    def capture_training_screenshot(self, automatic: bool = False) -> None:
        """Save a clean game-window/display frame for later model training."""

        if self.area_detection_worker is not None or self.selectors:
            self.status_label.setText(
                "Finish area detection or selection before taking a training shot."
            )
            return
        if self.training_capture_worker is not None:
            self.status_label.setText("A training screenshot is already being saved.")
            return
        region = self._training_capture_region()
        if region is None:
            self.status_label.setText(
                "Choose a game window or add an area before taking a training shot."
            )
            return

        self._training_capture_overlay_states = [
            (overlay, overlay._display_enabled)
            for overlay in self.overlays
        ]
        self._training_capture_visible_indicators = [
            indicator for indicator in self.preset_indicators if indicator.isVisible()
        ]
        self._training_capture_visible_editors = [
            editor for editor in self.area_editors if editor.isVisible()
        ]
        for overlay, _enabled in self._training_capture_overlay_states:
            overlay.set_display_enabled(False)
        for widget in (
            *self._training_capture_visible_indicators,
            *self._training_capture_visible_editors,
        ):
            widget.hide()
        self._training_capture_obs_was_visible = bool(
            self.obs_output is not None and self.obs_output.isVisible()
        )
        if self._training_capture_obs_was_visible and self.obs_output is not None:
            self.obs_output.hide()

        self._training_capture_main_was_active = self.isActiveWindow()
        if self._training_capture_main_was_active:
            self.hide()
        worker = TrainingCaptureWorker(
            region,
            self._training_capture_dataset_name(),
            project_training_screenshot_directory(),
        )
        self.training_capture_worker = worker
        self._training_capture_is_automatic = automatic
        worker.captured.connect(self._training_capture_captured)
        worker.saved.connect(self._training_capture_saved)
        worker.failed.connect(self._training_capture_failed)
        worker.finished.connect(self._training_capture_finished)
        self.training_capture_button.setEnabled(False)
        if not automatic:
            self.training_capture_button.setText("Capturing...")
            self.status_label.setText("Capturing one clean training screenshot...")
        QTimer.singleShot(160, worker.start)

    def toggle_automatic_training_capture(self, enabled: bool) -> None:
        """Start or stop periodic clean screenshots for detector training."""

        self._auto_training_capture_timer.stop()
        if not enabled:
            self.auto_training_capture_button.setText("Auto shots: Off")
            self.status_label.setText("Automatic training screenshots stopped.")
            return
        if self._training_capture_region() is None:
            self.auto_training_capture_button.blockSignals(True)
            self.auto_training_capture_button.setChecked(False)
            self.auto_training_capture_button.blockSignals(False)
            self.auto_training_capture_button.setText("Auto shots: Off")
            self.status_label.setText(
                "Choose a game window or add an area before enabling automatic shots."
            )
            return
        self.auto_training_capture_button.setText("Auto shots: On")
        self.status_label.setText(
            f"Automatic training screenshots enabled: "
            f"{project_training_screenshot_directory()}"
        )
        self._capture_automatic_training_screenshot()

    def _capture_automatic_training_screenshot(self) -> None:
        if not self.auto_training_capture_button.isChecked():
            return
        if self.training_capture_worker is not None:
            self._auto_training_capture_timer.start()
            return
        self.capture_training_screenshot(automatic=True)
        if self.training_capture_worker is None:
            self._auto_training_capture_timer.start()

    def _training_capture_region(self) -> CaptureRegion | None:
        if self.config.auto_game_enabled:
            target = find_game_window(
                list_game_windows(),
                self.config.auto_game_executable,
                self.config.auto_game_title,
            )
            if target is not None:
                left, top, right, bottom = target.client_rect
                return capture_region_from_display_rect(
                    QRect(left, top, right - left, bottom - top)
                )

        screens = list(QGuiApplication.screens())
        if not screens:
            return None
        selected = self.zone_table.currentRow()
        candidates = (
            [self.config.zones[selected]]
            if 0 <= selected < len(self.config.zones)
            else list(self.config.zones)
        )
        monitor_index = next(
            (
                zone.region.monitor_index
                for zone in candidates
                if 0 <= zone.region.monitor_index < len(screens)
            ),
            None,
        )
        if monitor_index is None:
            return None
        return capture_region_from_display_rect(QRect(screens[monitor_index].geometry()))

    def _training_capture_dataset_name(self) -> str:
        profile = self._active_glossary_profile.strip()
        if profile and profile not in {"auto", "general"}:
            return profile
        return self.config.active_preset.strip() or "general"

    def _training_capture_captured(self) -> None:
        for overlay, enabled in self._training_capture_overlay_states:
            overlay.set_display_enabled(enabled)
        for indicator in self._training_capture_visible_indicators:
            indicator.show_indicator()
        for editor in self._training_capture_visible_editors:
            editor.show()
            editor.raise_()
        self._training_capture_overlay_states = []
        self._training_capture_visible_indicators = []
        self._training_capture_visible_editors = []
        if self._training_capture_obs_was_visible and self.obs_output is not None:
            self.obs_output.show()
            self.obs_output.raise_()
        self._training_capture_obs_was_visible = False
        if self._training_capture_main_was_active:
            self.show()
            self.raise_()
            self.activateWindow()
        self._training_capture_main_was_active = False

    def _training_capture_saved(self, path: str) -> None:
        self.status_label.setText(f"Training screenshot saved: {path}")
        if not self._training_capture_is_automatic:
            self.training_capture_button.setText("Saved ✓")
            QTimer.singleShot(1400, self._reset_training_capture_button)

    def _training_capture_failed(self, message: str) -> None:
        self._training_capture_captured()
        self.status_label.setText(f"Training screenshot failed: {message}")

    def _training_capture_finished(self) -> None:
        worker = self.training_capture_worker
        self.training_capture_worker = None
        if worker is not None:
            worker.deleteLater()
        self.training_capture_button.setEnabled(True)
        if self.training_capture_button.text() == "Capturing...":
            self._reset_training_capture_button()
        self._training_capture_is_automatic = False
        if self.auto_training_capture_button.isChecked():
            self._auto_training_capture_timer.start()

    def _reset_training_capture_button(self) -> None:
        if self.training_capture_worker is None:
            self.training_capture_button.setText("Training shot")

    def show_live_caption_monitor(self) -> None:
        if self._live_caption_dialog is None:
            self._live_caption_dialog = LiveCaptionDialog(self)
            if self._latest_source or self._latest_translated:
                self._live_caption_dialog.append_caption(
                    self._latest_zone_name(),
                    self._latest_source,
                    self._latest_translated,
                    self._caption_source_kind(self._latest_lines),
                    self._target_language_name(),
                )
        self._live_caption_dialog.set_source_status(self._dialogue_status_message)
        self._live_caption_dialog.show()
        self._live_caption_dialog.raise_()
        self._live_caption_dialog.activateWindow()

    def show_latest_translation(self) -> None:
        if not self.latest_translation:
            return
        if self._latest_dialog is None:
            self._latest_dialog = LatestTranslationDialog(self)
            self._latest_dialog.correction_requested.connect(
                self._apply_latest_correction
            )
            self._latest_dialog.glossary_requested.connect(self._save_glossary_term)
        self._latest_dialog.set_latest(
            self._latest_zone_index,
            self._latest_zone_name(),
            self._latest_source,
            self._latest_translated,
            self._target_language_name(),
            force=not self._latest_dialog.isVisible(),
        )
        self._latest_dialog.show()
        self._latest_dialog.raise_()
        self._latest_dialog.activateWindow()

    def _target_language_name(self) -> str:
        return next(
            (
                label
                for label, value in TARGET_LANGUAGES
                if value == self.config.target_language
            ),
            "Translation",
        )

    def _latest_zone_name(self) -> str:
        if 0 <= self._latest_zone_index < len(self.config.zones):
            return self.config.zones[self._latest_zone_index].name
        return f"Area {self._latest_zone_index + 1}"

    @staticmethod
    def _caption_source_kind(lines: list[OverlayLine]) -> str:
        if any(line.role == "windows-caption" for line in lines):
            return "Windows captions"
        return "Voice" if any(line.role == "voice" for line in lines) else "OCR"

    def _dialogue_source_instruction(self) -> str:
        if self.config.dialogue_source == "windows":
            return "Windows Live Captions: press Win+Ctrl+L and keep its window open."
        if self.config.dialogue_source == "whisper":
            return "Direct WASAPI will listen when translation starts."
        return "Dialogue source: screen OCR only."

    def _translation_worker_status(self, message: str) -> None:
        self.status_label.setText(message)
        folded = message.casefold()
        if "windows live captions" in folded or "voice" in folded or "whisper" in folded:
            self._dialogue_status_message = message
            if self._live_caption_dialog is not None:
                self._live_caption_dialog.set_source_status(message)

    def _format_latest_translation(self) -> str:
        return (
            f"{self._latest_zone_name()}\n\nSOURCE\n{self._latest_source}\n\n"
            f"{self._target_language_name().upper()}\n{self._latest_translated}"
        )

    def _apply_latest_correction(
        self,
        zone_index: int,
        source: str,
        translated: str,
    ) -> None:
        cache = TranslationCache()
        try:
            cache.put_correction(
                self.config.translator,
                self.config.source_language,
                self.config.target_language,
                source,
                translated,
                self._current_glossary_profile(),
            )
        finally:
            cache.close()

        if zone_index == self._latest_zone_index and source == self._latest_source:
            self._latest_translated = translated
            if self._latest_lines:
                left = min(line.box[0] for line in self._latest_lines)
                top = min(line.box[1] for line in self._latest_lines)
                right = max(line.box[2] for line in self._latest_lines)
                bottom = max(line.box[3] for line in self._latest_lines)
                self._latest_lines = [OverlayLine((left, top, right, bottom), translated)]
                if 0 <= zone_index < len(self.overlays):
                    self.overlays[zone_index].set_lines(self._latest_lines)
            self.latest_translation = self._format_latest_translation()
        if self._latest_dialog is not None:
            self._latest_dialog.correction_saved(translated)
        if self.worker is not None:
            refresh = getattr(self.worker, "refresh_translation", None)
            if callable(refresh):
                refresh(zone_index)
        self.status_label.setText("Translation correction saved and applied live.")

    def _save_glossary_term(self, source_term: str, target_term: str) -> None:
        cache = TranslationCache()
        try:
            cache.put_glossary(
                self.config.source_language,
                self.config.target_language,
                source_term,
                target_term,
                self._current_glossary_profile(),
            )
        finally:
            cache.close()
        if self._latest_dialog is not None:
            self._latest_dialog.glossary_saved(source_term, target_term)
        if self.worker is not None:
            refresh = getattr(self.worker, "refresh_translation", None)
            if callable(refresh):
                refresh()
        self.status_label.setText("Glossary term saved; matching translations are refreshing.")

    def _current_glossary_profile(self) -> str:
        return (
            self._active_glossary_profile
            if self.config.glossary_profile == "auto"
            else self.config.glossary_profile
        )

    def _update_glossary_status(self) -> None:
        profile = self._current_glossary_profile()
        name = "LOTM" if profile == "lotm" else "General"
        prefix = "Detected" if self.config.glossary_profile == "auto" else "Using"
        self.glossary_status_label.setText(f"{prefix}: {name}")

    def _glossary_profile_selection_changed(self) -> None:
        profile = str(self.glossary_profile_combo.currentData() or "general")
        self.config.glossary_profile = profile
        if profile != "auto":
            self._active_glossary_profile = profile
        self._update_glossary_status()
        self.config.save()
        if self.worker is not None:
            setter = getattr(self.worker, "set_glossary_profile", None)
            if callable(setter):
                setter(profile)

    def _glossary_profile_detected(self, profile: str) -> None:
        self._active_glossary_profile = profile
        self._update_glossary_status()

    def detect_areas(self) -> None:
        if self.worker is not None:
            QMessageBox.information(
                self,
                "Translation is running",
                "Stop translation before detecting new areas.",
            )
            return
        if self.area_detection_worker is not None:
            return
        region = self._area_detection_source_region()
        if region is None:
            QMessageBox.information(
                self,
                "Display unavailable",
                "Open the game and select its window or an area on the correct display.",
            )
            return

        roboflow_api_key = os.environ.get(
            "ROBOFLOW_API_KEY", self.config.roboflow_api_key
        ).strip()
        roboflow_model = os.environ.get(
            "ROBOFLOW_UI_MODEL", self.config.roboflow_model
        ).strip() or DEFAULT_UI_MODEL
        if roboflow_api_key:
            answer = QMessageBox.question(
                self,
                "Send screenshot to Roboflow?",
                "Detect areas will send one captured gameplay screenshot to "
                "Roboflow for LOTM interface detection. The image may include "
                "anything visible inside the selected game window.\n\n"
                "Choose No to use local PaddleOCR only.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                roboflow_api_key = ""

        self._save_all_area_editor_changes()
        self._collapse_drawers()
        self._hide_area_editors()
        self._area_detection_was_visible = self.isVisible()
        self._set_area_detection_busy(True)
        worker = AreaDetectionWorker(
            region,
            str(self.language_combo.currentData() or self.config.source_language),
            self.config.min_confidence,
            self.config.ocr_profile,
            roboflow_api_key,
            roboflow_model,
        )
        self.area_detection_worker = worker
        worker.status.connect(self.status_label.setText)
        worker.captured.connect(self._area_detection_captured)
        worker.detected.connect(self._area_detection_ready)
        worker.failed.connect(self._area_detection_failed)
        worker.finished.connect(self._area_detection_finished)
        self.status_label.setText("Preparing one screen scan...")
        if self._area_detection_was_visible:
            self.hide()
        QTimer.singleShot(180, worker.start)

    def _area_detection_source_region(self) -> CaptureRegion | None:
        if self.config.auto_game_enabled:
            target = find_game_window(
                list_game_windows(),
                self.config.auto_game_executable,
                self.config.auto_game_title,
            )
            if target is None:
                return None
            left, top, right, bottom = target.client_rect
            return capture_region_from_display_rect(
                QRect(left, top, right - left, bottom - top)
            )

        screens = list(QGuiApplication.screens())
        if not screens:
            return None
        monitor_index: int | None = None
        selected = self.zone_table.currentRow()
        if 0 <= selected < len(self.config.zones):
            candidate = self.config.zones[selected].region.monitor_index
            if 0 <= candidate < len(screens):
                monitor_index = candidate
        if monitor_index is None and len(screens) > 1:
            labels = [
                f"Display {index + 1} — {screen.geometry().width()} × "
                f"{screen.geometry().height()}"
                for index, screen in enumerate(screens)
            ]
            label, accepted = QInputDialog.getItem(
                self,
                "Detect translation areas",
                "Game display",
                labels,
                0,
                False,
            )
            if not accepted:
                return None
            monitor_index = labels.index(label)
        if monitor_index is None:
            screen = QGuiApplication.screenAt(self.frameGeometry().center())
            try:
                monitor_index = screens.index(screen) if screen is not None else 0
            except ValueError:
                monitor_index = 0
        return capture_region_from_display_rect(QRect(screens[monitor_index].geometry()))

    def _area_detection_captured(self) -> None:
        if self._area_detection_was_visible and self.isHidden():
            self.show()
            self.raise_()
            self.activateWindow()
        self.status_label.setText("Analyzing the captured game screen...")

    def _area_detection_ready(self, zones: list[TranslationZone]) -> None:
        self._area_detection_captured()
        if not zones:
            self._rebuild_area_editors()
            QMessageBox.information(
                self,
                "No translation areas detected",
                "No complete Japanese or Chinese text groups were found. Show the "
                "dialogue or menu you want to translate, then try again.",
            )
            self.status_label.setText("No translation areas detected.")
            return
        if self.config.zones:
            answer = QMessageBox.question(
                self,
                "Replace current areas?",
                f"Detected {len(zones)} suggested area(s). Replace the "
                f"{len(self.config.zones)} area(s) in this preset?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._rebuild_area_editors()
                self.status_label.setText("Detected areas were not applied.")
                return

        self.config.auto_game_enabled = False
        self.config.zones = list(zones)
        self._save_ui_config()
        self._refresh_zone_list(0)
        self._rebuild_overlays()
        self.status_label.setText(
            f"Detected {len(zones)} suggested area(s). Review the dashed boxes before Start."
        )
        QMessageBox.information(
            self,
            "Translation areas detected",
            f"Created {len(zones)} editable suggestion(s). Drag or resize the dashed "
            "boxes, remove unwanted areas, and change a mode if needed before Start.",
        )

    def _area_detection_failed(self, message: str) -> None:
        self._area_detection_captured()
        self._rebuild_area_editors()
        self.status_label.setText(f"Area detection failed: {message}")
        QMessageBox.warning(self, "Area detection failed", message)

    def _area_detection_finished(self) -> None:
        worker = self.area_detection_worker
        self.area_detection_worker = None
        if worker is not None:
            worker.deleteLater()
        self._set_area_detection_busy(False)

    def _set_area_detection_busy(self, busy: bool) -> None:
        self.detect_areas_button.setText("Detecting..." if busy else "Detect areas")
        self.detect_areas_button.setEnabled(not busy)
        for control in (
            self.select_button,
            self.auto_game_button,
            self.area_tools_button,
            self.settings_button,
            self.language_combo,
            self.target_language_combo,
            self.preset_combo,
            self.new_preset_button,
            self.rename_preset_button,
            self.zone_table,
            self.start_button,
        ):
            control.setEnabled(not busy)
        self.delete_preset_button.setEnabled(
            not busy and len(self.config.preset_names()) > 1
        )

    def select_region(self) -> None:
        self.config.auto_game_enabled = False
        self._begin_selection(None)

    def select_game_window(self) -> None:
        if self.worker is not None:
            QMessageBox.information(
                self, "Translation is running", "Stop translation before changing the game window."
            )
            return
        windows = list_game_windows()
        if not windows:
            QMessageBox.information(
                self,
                "No game windows found",
                "Open the game in windowed or borderless-windowed mode, then try again.",
            )
            return
        labels = [window.label for window in windows]
        selected_label, accepted = QInputDialog.getItem(
            self,
            "Choose game window",
            "Running window",
            labels,
            0,
            False,
        )
        if not accepted:
            return
        try:
            selected = windows[labels.index(selected_label)]
        except ValueError:
            return
        self._apply_game_window(selected)

    def _apply_game_window(self, window: GameWindow, save: bool = True) -> bool:
        left, top, right, bottom = window.client_rect
        region = capture_region_from_display_rect(
            QRect(left, top, right - left, bottom - top)
        )
        if region is None:
            if save:
                QMessageBox.warning(
                    self, "Game window unavailable", "The selected game window is outside available displays."
                )
            return False
        self.config.auto_game_enabled = True
        self.config.auto_game_executable = window.executable
        self.config.auto_game_title = window.title
        self.config.zones = [TranslationZone(region, "auto", window.title or "Game window")]
        if save:
            self._save_ui_config()
            self._refresh_zone_list(0)
            self._rebuild_overlays()
            self.status_label.setText(f"Auto Game Mode: {window.title}")
        return True

    def _refresh_auto_game_window(self) -> bool:
        if not self.config.auto_game_enabled:
            return True
        target = find_game_window(
            list_game_windows(),
            self.config.auto_game_executable,
            self.config.auto_game_title,
        )
        if target is None:
            return False
        return self._apply_game_window(target, save=False)

    def _begin_selection(self, replace_index: int | None) -> None:
        if self.worker is not None and self.worker.isRunning():
            self._selection_after_stop_requested = True
            self._selection_after_stop_index = replace_index
            self._resume_after_selection = True
            self._restart_after_stop = False
            self.stop_translation()
            return
        self._open_selection(replace_index)

    def _open_selection(self, replace_index: int | None) -> None:
        self._save_all_area_editor_changes()
        self._hide_area_editors()
        self._close_selectors()
        self._pending_replace_index = replace_index
        screens = list(QGuiApplication.screens())
        if not screens:
            QMessageBox.warning(self, "No displays found", "Windows did not report an available display.")
            return
        for screen in screens:
            selector = RegionSelector(screen)
            selector.selected.connect(self._region_selected)
            selector.cancelled.connect(self._selection_cancelled)
            self.selectors.append(selector)
            selector.show()
        action = "Reselecting area" if replace_index is not None else "Adding area"
        self.status_label.setText(
            f"{action} — drag on any of the {len(screens)} available display(s)."
        )

    def _region_selected(self, region: CaptureRegion) -> None:
        self._close_selectors()
        zones = list(self.config.zones)
        valid_modes = {value for _label, value in MODE_CHOICES}
        mode = self.config.display_mode if self.config.display_mode in valid_modes else "auto"
        index = self._pending_replace_index
        if index is not None and 0 <= index < len(zones):
            existing = zones[index]
            zones[index] = replace(existing, region=region)
            selected_index = index
        else:
            selected_index = len(zones)
            zones.append(TranslationZone(region, mode, f"Area {selected_index + 1}"))
        self.config.zones = zones
        self._pending_replace_index = None
        self._save_ui_config()
        self._refresh_zone_list(selected_index)
        self._rebuild_overlays()
        self.status_label.setText("Area saved. Add another area or start translating.")
        self._resume_translation_after_selection()

    def _selection_cancelled(self) -> None:
        self._close_selectors()
        self._pending_replace_index = None
        self.status_label.setText("Area selection cancelled.")
        self._rebuild_area_editors()
        self._resume_translation_after_selection()

    def _resume_translation_after_selection(self) -> None:
        if not self._resume_after_selection:
            return
        self._resume_after_selection = False
        if self.config.zones and any(zone.enabled for zone in self.config.zones):
            QTimer.singleShot(0, self.start_translation)

    def _close_selectors(self) -> None:
        selectors = self.selectors
        self.selectors = []
        for selector in selectors:
            selector.close()
            selector.deleteLater()

    def _remove_area_from_editor(self, row: int) -> None:
        if self.worker is not None:
            return
        zones = list(self.config.zones)
        if not (0 <= row < len(zones)):
            return
        zones.pop(row)
        self.config.zones = zones
        self._save_ui_config()
        self._refresh_zone_list(min(row, len(zones) - 1))
        self._rebuild_overlays()
        self.status_label.setText("Area removed." if zones else "Add a screen area to begin.")

    def _zone_selection_changed(self, row: int) -> None:
        valid = 0 <= row < len(self.config.zones)
        if not valid:
            self._update_region_label()
            return
        if self.worker is None and 0 <= row < len(self.area_editors):
            self.area_editors[row].raise_()
        self._update_region_label()

    def _zone_mode_changed(self, row: int, mode: str) -> None:
        valid_modes = {value for _label, value in MODE_CHOICES}
        if mode not in valid_modes or not (0 <= row < len(self.config.zones)):
            return
        if self.config.zones[row].mode == mode:
            return
        self._save_all_area_editor_changes()
        self.zone_table.setCurrentCell(row, 1)
        zones = list(self.config.zones)
        zones[row] = replace(zones[row], mode=mode)
        self.config.zones = zones
        self.config.display_mode = zones[row].mode
        self._save_ui_config()
        self._refresh_zone_list(row)
        self._rebuild_overlays()
        if self.worker is not None:
            self._restart_after_stop = True
            self.stop_translation()

    def _zone_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._zone_enabled_changed(item)
        elif item.column() == 1:
            self._zone_name_changed(item)

    def _zone_enabled_changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if not (0 <= row < len(self.config.zones)):
            return
        enabled = item.checkState() == Qt.CheckState.Checked
        self._save_all_area_editor_changes()
        zones = list(self.config.zones)
        if zones[row].enabled == enabled:
            return
        zones[row] = replace(zones[row], enabled=enabled)
        self.config.zones = zones
        if 0 <= row < len(self.overlays):
            if enabled:
                self.overlays[row].set_display_enabled(self.config.overlay_enabled)
            else:
                self.overlays[row].clear()
        if self.worker is not None:
            self.worker.set_zone_enabled(row, enabled)
            self._show_preset_indicators()
        self._save_ui_config()
        state = "enabled" if enabled else "disabled"
        self.status_label.setText(f"{zones[row].name} {state}.")
        self._refresh_zone_list(row)
        self._rebuild_area_editors()

    def _zone_name_changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if self.worker is not None or not (0 <= row < len(self.config.zones)):
            return
        name = item.text().strip() or f"Area {row + 1}"
        self._save_all_area_editor_changes()
        if item.text() != name:
            self.zone_table.blockSignals(True)
            item.setText(name)
            self.zone_table.blockSignals(False)
        zones = list(self.config.zones)
        zones[row] = replace(zones[row], name=name)
        self.config.zones = zones
        self._save_ui_config()
        self._rebuild_area_editors()

    def _overlay_opacity_changed(self, opacity: int) -> None:
        self.config.overlay_background_opacity = max(0, min(80, int(opacity)))
        self.live_opacity_value.setText(f"{self.config.overlay_background_opacity}%")
        for overlay in self.overlays:
            overlay.set_background_opacity(self.config.overlay_background_opacity)
        self._refresh_obs_output()
        self._opacity_save_timer.start()

    def _overlay_visibility_changed(self, enabled: bool) -> None:
        self.config.overlay_enabled = bool(enabled)
        for zone, overlay in zip(self.config.zones, self.overlays):
            overlay.set_display_enabled(self.config.overlay_enabled and zone.enabled)
        if self.worker is None:
            for editor in self.area_editors:
                editor.setVisible(self.config.overlay_enabled)
                if self.config.overlay_enabled:
                    editor.raise_()
        if enabled and self.worker is not None:
            self._show_preset_indicators()
        else:
            self._hide_preset_indicators()
        self._refresh_obs_output()
        self._opacity_save_timer.start()

    def start_translation(self) -> None:
        if self.worker is not None:
            return
        if self.config.auto_game_enabled:
            if not self._refresh_auto_game_window():
                QMessageBox.information(
                    self,
                    "Game is not running",
                    f'Open "{self.config.auto_game_title or "the selected game"}" in '
                    "windowed or borderless-windowed mode, then press Start again.",
                )
                return
            self._refresh_zone_list(0)
            self._rebuild_overlays()
        if not self.config.zones:
            QMessageBox.information(self, "No translation areas", "Add at least one screen area first.")
            return
        if not any(zone.enabled for zone in self.config.zones):
            QMessageBox.information(
                self,
                "No enabled areas",
                "Enable at least one translation area before starting.",
            )
            return
        self._save_all_area_editor_changes()
        self._collapse_drawers()
        self._hide_area_editors()
        self._show_preset_indicators()
        self._save_ui_config()
        worker_config = replace(self.config, zones=list(self.config.zones))
        self._stopping = False
        self.worker = TranslationWorker(worker_config)
        self._dialogue_status_message = self._dialogue_source_instruction()
        self.worker.status.connect(self._translation_worker_status)
        self.worker.translated.connect(self._show_translation)
        profile_signal = getattr(self.worker, "glossary_profile_changed", None)
        if profile_signal is not None:
            profile_signal.connect(self._glossary_profile_detected)
        self.worker.failed.connect(self._show_error)
        self.worker.finished.connect(self._worker_finished)
        self._set_settings_enabled(False)
        self.worker.start()
        self._start_automatic_area_detection()

    def stop_translation(self) -> None:
        if self.worker is None:
            return
        self._stopping = True
        self._stop_automatic_area_detection()
        self._clear_overlays()
        if not self._restart_after_stop:
            self._hide_preset_indicators()
        self.status_label.setText("Stopping...")
        self.worker.stop()
        self.stop_button.setEnabled(False)

    def toggle_translation(self) -> None:
        if self.worker is not None:
            self.stop_translation()
        else:
            self.start_translation()

    def scan_now(self) -> None:
        if self.worker is None:
            self.status_label.setText("Start translation before requesting a scan.")
            return
        self.worker.scan_now()
        self.status_label.setText("Scanning now...")

    def cycle_preset(self, direction: int = 1) -> None:
        names = self.config.preset_names()
        if len(names) <= 1:
            self.status_label.setText("Create another preset before using F11.")
            if self.worker is not None:
                self._show_preset_indicators()
            return
        try:
            current_index = names.index(self.config.active_preset)
        except ValueError:
            current_index = -1
        step = -1 if direction < 0 else 1
        next_name = names[(current_index + step) % len(names)]
        self.preset_combo.setCurrentText(next_name)

    def previous_preset(self) -> None:
        self.cycle_preset(-1)

    def _show_translation(
        self,
        zone_index: int,
        lines: list[OverlayLine],
        source: str,
        translated: str,
    ) -> None:
        if self._stopping:
            return
        if not (0 <= zone_index < len(self.config.zones)) or not self.config.zones[zone_index].enabled:
            return
        if 0 <= zone_index < len(self.overlays):
            self.overlays[zone_index].set_lines(lines)
        self._refresh_obs_output()
        zone_name = (
            self.config.zones[zone_index].name
            if 0 <= zone_index < len(self.config.zones)
            else f"Area {zone_index + 1}"
        )
        if source or translated:
            self._latest_zone_index = zone_index
            self._latest_source = source
            self._latest_translated = translated
            self._latest_lines = list(lines)
            self.latest_translation = self._format_latest_translation()
            self.latest_button.setEnabled(True)
            if self._latest_dialog is not None and self._latest_dialog.isVisible():
                self._latest_dialog.set_latest(
                    zone_index,
                    zone_name,
                    source,
                    translated,
                    self._target_language_name(),
                )
            if self._live_caption_dialog is not None:
                self._live_caption_dialog.append_caption(
                    zone_name,
                    source,
                    translated,
                    self._caption_source_kind(lines),
                    self._target_language_name(),
                )

    def _show_error(self, message: str) -> None:
        self.status_label.setText(message)

    def _worker_finished(self) -> None:
        self._clear_overlays()
        self.worker = None
        self._stopping = False
        self._remove_automatic_zones()
        self._set_settings_enabled(True)
        if self._selection_after_stop_requested:
            self._hide_preset_indicators()
            replace_index = self._selection_after_stop_index
            self._selection_after_stop_requested = False
            self._selection_after_stop_index = None
            self._restart_after_stop = False
            self.status_label.setText("Ready to select an area...")
            QTimer.singleShot(0, lambda: self._open_selection(replace_index))
            return
        if self._restart_after_stop:
            self._restart_after_stop = False
            if self.config.zones and any(zone.enabled for zone in self.config.zones):
                self.status_label.setText("Applying area changes...")
                QTimer.singleShot(0, self.start_translation)
            else:
                self.status_label.setText("Preset has no enabled areas.")
                self._hide_preset_indicators()
                self._rebuild_area_editors()
            return
        self.status_label.setText("Stopped")
        self._hide_preset_indicators()
        self._rebuild_area_editors()

    def _clear_overlays(self) -> None:
        for overlay in self.overlays:
            overlay.clear()
        self._refresh_obs_output()

    def _start_automatic_area_detection(self) -> None:
        if not self.config.automatic_ui_detection_enabled or self.worker is None:
            return
        if self.automatic_area_detection_worker is not None:
            self._automatic_detection_restart_requested = True
            return
        api_key = os.environ.get(
            "ROBOFLOW_API_KEY", self.config.roboflow_api_key
        ).strip()
        if not api_key:
            self.status_label.setText(
                "Live UI detection needs a Roboflow API key in Settings."
            )
            return
        region = self._automatic_area_source_region()
        if region is None:
            self.status_label.setText(
                "Live UI detection could not find the game display."
            )
            return
        model = os.environ.get(
            "ROBOFLOW_UI_MODEL", self.config.roboflow_model
        ).strip() or DEFAULT_UI_MODEL
        detector = AutomaticAreaDetectionWorker(
            region,
            self.config.source_language,
            self.config.min_confidence,
            self.config.ocr_profile,
            api_key,
            model,
            self.config.automatic_ui_detection_interval_seconds,
        )
        self.automatic_area_detection_worker = detector
        detector.status.connect(self.status_label.setText)
        detector.detected.connect(self._automatic_areas_ready)
        detector.finished.connect(self._automatic_area_detection_finished)
        detector.start()

    def _stop_automatic_area_detection(self) -> None:
        detector = self.automatic_area_detection_worker
        if detector is not None:
            detector.stop()

    def _automatic_area_detection_finished(self) -> None:
        detector = self.automatic_area_detection_worker
        self.automatic_area_detection_worker = None
        if detector is not None:
            detector.deleteLater()
        restart = self._automatic_detection_restart_requested
        self._automatic_detection_restart_requested = False
        if (
            restart
            and self.worker is not None
            and not self._stopping
            and self.config.automatic_ui_detection_enabled
        ):
            QTimer.singleShot(0, self._start_automatic_area_detection)

    def _automatic_area_source_region(self) -> CaptureRegion | None:
        if self.config.auto_game_enabled:
            target = find_game_window(
                list_game_windows(),
                self.config.auto_game_executable,
                self.config.auto_game_title,
            )
            if target is not None:
                left, top, right, bottom = target.client_rect
                return capture_region_from_display_rect(
                    QRect(left, top, right - left, bottom - top)
                )
        screens = list(QGuiApplication.screens())
        fixed = next(
            (zone for zone in self.config.zones if zone.fixed and zone.enabled),
            None,
        )
        monitor_index = fixed.region.monitor_index if fixed is not None else 0
        if not 0 <= monitor_index < len(screens):
            return None
        return capture_region_from_display_rect(screens[monitor_index].geometry())

    def _automatic_areas_ready(self, detected: list[TranslationZone]) -> None:
        if self.worker is None or self._stopping:
            return
        merged = self.area_detection_controller.reconcile(
            self.config.zones,
            detected,
        )
        if _zone_signatures(merged) == _zone_signatures(self.config.zones):
            return
        self.config.zones = merged
        self._refresh_zone_list(0)
        self._rebuild_overlays()
        self.worker.set_zones(merged)

    def _remove_automatic_zones(self) -> None:
        fixed = [zone for zone in self.config.zones if zone.fixed]
        if len(fixed) == len(self.config.zones):
            return
        self.config.zones = fixed
        self._refresh_zone_list(0)
        self._rebuild_overlays()


    def _save_ui_config(self) -> None:
        self.config.source_language = str(self.language_combo.currentData() or "japan")
        self.config.target_language = str(
            self.target_language_combo.currentData() or "en"
        )
        self.config.glossary_profile = str(
            self.glossary_profile_combo.currentData() or "general"
        )
        self.config.save()

    def _set_settings_enabled(self, enabled: bool) -> None:
        self.language_combo.setEnabled(enabled)
        self.target_language_combo.setEnabled(enabled)
        self.glossary_profile_combo.setEnabled(True)
        self.settings_button.setEnabled(enabled)
        self.tools_toggle_button.setEnabled(True)
        self.area_tools_button.setEnabled(enabled)
        self.preset_tools_button.setEnabled(enabled)
        self.detect_areas_button.setEnabled(
            enabled and self.area_detection_worker is None
        )
        self.select_button.setEnabled(True)
        self.auto_game_button.setEnabled(enabled)
        self.preset_combo.setEnabled(True)
        self.new_preset_button.setEnabled(enabled)
        self.rename_preset_button.setEnabled(enabled)
        self.delete_preset_button.setEnabled(
            enabled and len(self.config.preset_names()) > 1
        )
        self.start_button.setEnabled(enabled)
        self.stop_button.setEnabled(not enabled)
        self.start_button.setVisible(enabled)
        self.stop_button.setVisible(not enabled)
        self.zone_table.setEnabled(True)
        self.zone_table.setEditTriggers(
            (
                QAbstractItemView.EditTrigger.DoubleClicked
                | QAbstractItemView.EditTrigger.EditKeyPressed
            )
            if enabled
            else QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._refresh_zone_list(self.zone_table.currentRow())
        self._zone_selection_changed(self.zone_table.currentRow())

    def _refresh_zone_list(self, selected_index: int | None = None) -> None:
        if selected_index is None:
            selected_index = self.zone_table.currentRow()
        self.zone_table.blockSignals(True)
        self.zone_table.clearContents()
        self.zone_table.setRowCount(len(self.config.zones))
        for index, zone in enumerate(self.config.zones):
            region = zone.region
            enabled_item = QTableWidgetItem()
            enabled_flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            if zone.fixed:
                enabled_flags |= Qt.ItemFlag.ItemIsUserCheckable
            enabled_item.setFlags(enabled_flags)
            enabled_item.setCheckState(
                Qt.CheckState.Checked if zone.enabled else Qt.CheckState.Unchecked
            )
            enabled_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            enabled_item.setToolTip(
                "Click to enable or disable this area. This stays available while translating."
            )
            self.zone_table.setItem(index, 0, enabled_item)

            name_item = QTableWidgetItem(zone.name)
            name_item.setToolTip(
                "Fixed preset area — double-click to rename"
                if zone.fixed
                else "Temporary Roboflow area — refreshed automatically"
            )
            if not zone.fixed:
                name_item.setForeground(QBrush(QColor("#60a5fa")))
            if not zone.enabled:
                name_item.setForeground(QBrush(QColor("#64748b")))
            self.zone_table.setItem(index, 1, name_item)

            mode_combo = QComboBox()
            mode_combo.setObjectName("modeChoice")
            for label, value in MODE_CHOICES:
                mode_combo.addItem(label, value)
            self._select_data(mode_combo, zone.mode)
            mode_combo.setToolTip(
                "Auto groups text naturally; manual modes override the grouping"
            )
            mode_combo.setEnabled(zone.enabled and zone.fixed)
            mode_combo.currentIndexChanged.connect(
                lambda _choice, combo=mode_combo, row=index: self._zone_mode_changed(
                    row, str(combo.currentData() or "auto")
                )
            )
            self.zone_table.setCellWidget(index, 2, mode_combo)

            size_item = QTableWidgetItem(
                f"{region.display_width} × {region.display_height}"
            )
            size_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            size_item.setFlags(size_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            size_item.setToolTip(
                "Fixed" if zone.fixed else "Automatic — not saved in the preset"
            )
            if not zone.enabled:
                size_item.setForeground(QBrush(QColor("#64748b")))
            self.zone_table.setItem(index, 3, size_item)
            self.zone_table.setRowHeight(index, 40)
        self.zone_table.blockSignals(False)
        if self.config.zones:
            selected_index = max(0, min(selected_index, len(self.config.zones) - 1))
            self.zone_table.setCurrentCell(selected_index, 1)
        else:
            self._zone_selection_changed(-1)

    def _rebuild_overlays(self) -> None:
        for overlay in self.overlays:
            overlay.close()
        self.overlays = []
        for zone in self.config.zones:
            overlay = TranslationOverlay()
            overlay.configure(
                zone,
                self.config.overlay_background_opacity,
                self.config.overlay_capture_visible,
            )
            overlay.set_display_enabled(self.config.overlay_enabled and zone.enabled)
            self.overlays.append(overlay)
        self._refresh_obs_output()
        self._rebuild_area_editors()

    def _rebuild_area_editors(self) -> None:
        self._close_area_editors()
        if self.worker is not None or self.selectors:
            return
        for index, zone in enumerate(self.config.zones):
            editor = AreaEditor(index, zone)
            editor.save_requested.connect(self._save_area_editor)
            editor.remove_requested.connect(self._remove_area_from_editor)
            editor.selected.connect(
                lambda row: self.zone_table.setCurrentCell(row, 1)
            )
            self.area_editors.append(editor)
            editor.setVisible(self.config.overlay_enabled)
            if self.config.overlay_enabled:
                editor.raise_()

    def _hide_area_editors(self) -> None:
        for editor in self.area_editors:
            editor.hide()

    def _close_area_editors(self) -> None:
        editors = self.area_editors
        self.area_editors = []
        for editor in editors:
            editor.close()
            editor.deleteLater()

    def _show_preset_indicators(self) -> None:
        self._hide_preset_indicators()
        if not self.config.overlay_enabled:
            return
        screens = list(QGuiApplication.screens())
        if not screens:
            return
        monitor_indices = sorted(
            {
                zone.region.monitor_index
                for zone in self.config.zones
                if zone.enabled and 0 <= zone.region.monitor_index < len(screens)
            }
        )
        if not monitor_indices:
            monitor_indices = [0]
        for monitor_index in monitor_indices:
            indicator = PresetIndicator(
                self.config.active_preset,
                screens[monitor_index],
            )
            self.preset_indicators.append(indicator)
            indicator.show_indicator()

    def _hide_preset_indicators(self) -> None:
        indicators = self.preset_indicators
        self.preset_indicators = []
        for indicator in indicators:
            indicator.close()
            indicator.deleteLater()

    def _save_area_editor(self, index: int, display_rect: QRect) -> None:
        if self.worker is not None or not (0 <= index < len(self.config.zones)):
            return
        region = capture_region_from_display_rect(display_rect)
        if region is None:
            return
        zones = list(self.config.zones)
        zones[index] = replace(zones[index], region=region)
        self.config.zones = zones
        self._save_ui_config()
        if 0 <= index < len(self.area_editors):
            self.area_editors[index].commit(zones[index])
        if 0 <= index < len(self.overlays):
            self.overlays[index].configure(
                zones[index],
                self.config.overlay_background_opacity,
                self.config.overlay_capture_visible,
            )
        self._refresh_zone_list(index)
        self.status_label.setText(
            f"{zones[index].name} saved — {region.display_width} × "
            f"{region.display_height}."
        )

    def _save_all_area_editor_changes(self) -> None:
        if self.worker is not None or not self.area_editors:
            return
        zones = list(self.config.zones)
        changed: list[int] = []
        for editor in self.area_editors:
            if not editor.is_dirty or not (0 <= editor.index < len(zones)):
                continue
            region = capture_region_from_display_rect(editor.geometry())
            if region is None:
                continue
            zones[editor.index] = replace(zones[editor.index], region=region)
            changed.append(editor.index)
        if not changed:
            return
        self.config.zones = zones
        self._save_ui_config()
        for index in changed:
            if 0 <= index < len(self.area_editors):
                self.area_editors[index].commit(zones[index])
            if 0 <= index < len(self.overlays):
                self.overlays[index].configure(
                    zones[index],
                    self.config.overlay_background_opacity,
                    self.config.overlay_capture_visible,
                )

    def _update_region_label(self) -> None:
        row = self.zone_table.currentRow()
        if not (0 <= row < len(self.config.zones)):
            self.zone_table.setToolTip("Click Add to select a dialogue box or menu area.")
            return
        region = self.config.zones[row].region
        self.zone_table.setToolTip(
            f"Display {region.monitor_index + 1}  •  {region.display_width} × "
            f"{region.display_height} pixels  •  position {region.display_x}, {region.display_y}"
        )

    def closeEvent(self, event: object) -> None:
        self._save_all_area_editor_changes()
        self._auto_training_capture_timer.stop()
        self._save_ui_config()
        self._close_selectors()
        self._close_area_editors()
        self._hide_preset_indicators()
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
        if self.area_detection_worker is not None:
            self.area_detection_worker.requestInterruption()
            self.area_detection_worker.wait(3000)
        if self.automatic_area_detection_worker is not None:
            self.automatic_area_detection_worker.stop()
            self.automatic_area_detection_worker.wait(3000)
        if self.training_capture_worker is not None:
            self.training_capture_worker.requestInterruption()
            self.training_capture_worker.wait(3000)
        if self.obs_output is not None:
            output = self.obs_output
            self.obs_output = None
            output.close()
        for overlay in self.overlays:
            overlay.close()
        event.accept()  # type: ignore[attr-defined]

    @staticmethod
    def _select_data(combo: QComboBox, value: object) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)
