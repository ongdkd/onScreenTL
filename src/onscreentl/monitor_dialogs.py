"""Live-caption history and correction dialogs."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Signal
from PySide6.QtGui import QGuiApplication, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

class LiveCaptionDialog(QDialog):
    """A bounded, follow-along log of live Voice and OCR translations."""

    MAX_BLOCKS = 600

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_signature: tuple[str, str, str, str] | None = None
        self._entry_count = 0
        self.setWindowTitle("Live translation monitor — OnScreenTL")
        self.setMinimumSize(520, 360)
        self.resize(700, 520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)

        title = QLabel("Live translation monitor")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)

        self.context_label = QLabel("Waiting for Voice or OCR captions…")
        self.context_label.setObjectName("muted")
        self.context_label.setWordWrap(True)
        layout.addWidget(self.context_label)

        self.source_status_label = QLabel("Dialogue source is waiting to start.")
        self.source_status_label.setObjectName("status")
        self.source_status_label.setWordWrap(True)
        layout.addWidget(self.source_status_label)

        self.caption_view = QTextEdit()
        self.caption_view.setReadOnly(True)
        self.caption_view.setPlaceholderText(
            "Start translating to monitor dialogue and OCR captions here."
        )
        self.caption_view.document().setMaximumBlockCount(self.MAX_BLOCKS)
        layout.addWidget(self.caption_view, 1)

        footer = QHBoxLayout()
        self.follow_checkbox = QCheckBox("Follow latest")
        self.follow_checkbox.setChecked(True)
        self.clear_button = QPushButton("Clear")
        self.copy_button = QPushButton("Copy all")
        footer.addWidget(self.follow_checkbox)
        footer.addStretch()
        footer.addWidget(self.clear_button)
        footer.addWidget(self.copy_button)
        layout.addLayout(footer)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

        self.clear_button.clicked.connect(self.clear_history)
        self.copy_button.clicked.connect(self.copy_all)

    @property
    def entry_count(self) -> int:
        return self._entry_count

    def append_caption(
        self,
        zone_name: str,
        source: str,
        translated: str,
        source_kind: str,
        target_name: str,
    ) -> bool:
        source = source.strip()
        translated = translated.strip()
        if not source and not translated:
            return False

        source_kind = {
            "voice": "Voice",
            "windows": "Windows captions",
            "windows captions": "Windows captions",
        }.get(source_kind.casefold(), "OCR")
        signature = (zone_name, source, translated, source_kind)
        if signature == self._last_signature:
            return False

        parts = [
            f"[{datetime.now().strftime('%H:%M:%S')}] {zone_name} · {source_kind}"
        ]
        if source:
            parts.append(f"Source: {source}")
        if translated:
            parts.append(f"{target_name}: {translated}")

        cursor = self.caption_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if self._entry_count:
            cursor.insertText("\n\n")
        cursor.insertText("\n".join(parts))

        self._last_signature = signature
        self._entry_count += 1
        self.context_label.setText(
            f"{self._entry_count} received  •  {source_kind}  •  {zone_name}"
        )
        if self.follow_checkbox.isChecked():
            self.caption_view.setTextCursor(cursor)
            self.caption_view.ensureCursorVisible()
        return True

    def clear_history(self) -> None:
        self.caption_view.clear()
        self._last_signature = None
        self._entry_count = 0
        self.context_label.setText("Waiting for Voice or OCR captions…")

    def copy_all(self) -> None:
        text = self.caption_view.toPlainText()
        if text:
            QGuiApplication.clipboard().setText(text)
            self.context_label.setText(
                f"Copied {self._entry_count} caption(s) to the clipboard."
            )

    def set_source_status(self, message: str) -> None:
        self.source_status_label.setText(message)


class LatestTranslationDialog(QDialog):
    correction_requested = Signal(int, str, str)
    glossary_requested = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._zone_index = -1
        self._source = ""
        self._original_translation = ""
        self.setWindowTitle("Latest translation — OnScreenTL")
        self.resize(680, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)
        self.context_label = QLabel("Latest translation")
        self.context_label.setObjectName("dialogTitle")
        layout.addWidget(self.context_label)

        source_label = QLabel("Source (select a term to copy it into the glossary)")
        source_label.setObjectName("fieldLabel")
        layout.addWidget(source_label)
        self.source_view = QTextEdit()
        self.source_view.setReadOnly(True)
        self.source_view.setMaximumHeight(150)
        layout.addWidget(self.source_view)

        translation_label = QLabel("Corrected translation")
        translation_label.setObjectName("fieldLabel")
        layout.addWidget(translation_label)
        self.translation_edit = QTextEdit()
        self.translation_edit.setPlaceholderText("Edit the translation here")
        layout.addWidget(self.translation_edit, 1)

        correction_row = QHBoxLayout()
        self.apply_correction_button = QPushButton("Apply correction")
        self.reset_button = QPushButton("Reset")
        correction_row.addWidget(self.apply_correction_button)
        correction_row.addWidget(self.reset_button)
        correction_row.addStretch()
        layout.addLayout(correction_row)

        glossary_card = QFrame()
        glossary_card.setObjectName("card")
        glossary_layout = QFormLayout(glossary_card)
        glossary_layout.setContentsMargins(12, 12, 12, 12)
        glossary_layout.setSpacing(8)
        self.source_term_edit = QLineEdit()
        self.source_term_edit.setPlaceholderText("Example: 通灵")
        self.target_term_edit = QLineEdit()
        self.target_term_edit.setPlaceholderText("Preferred translation")
        self.save_glossary_button = QPushButton("Save glossary term")
        glossary_layout.addRow("Source term", self.source_term_edit)
        glossary_layout.addRow("Preferred term", self.target_term_edit)
        glossary_layout.addRow("", self.save_glossary_button)
        layout.addWidget(glossary_card)

        self.status_label = QLabel(
            "Corrections update the current overlay and are reused from the cache. "
            "Glossary terms affect future matching text."
        )
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

        self.apply_correction_button.clicked.connect(self._request_correction)
        self.reset_button.clicked.connect(self._reset_translation)
        self.save_glossary_button.clicked.connect(self._request_glossary)
        self.source_view.selectionChanged.connect(self._copy_source_selection)
        self.translation_edit.selectionChanged.connect(self._copy_target_selection)

    def set_latest(
        self,
        zone_index: int,
        zone_name: str,
        source: str,
        translated: str,
        target_name: str,
        force: bool = False,
    ) -> bool:
        document = self.translation_edit.document()
        if (
            not force
            and self.isVisible()
            and document.isModified()
            and (zone_index != self._zone_index or source != self._source)
        ):
            self.status_label.setText(
                "A newer translation arrived. Your unsaved edit is being kept; "
                "apply it or press Reset before loading another item."
            )
            return False
        if not force and document.isModified():
            return False
        self._zone_index = zone_index
        self._source = source
        self._original_translation = translated
        self.context_label.setText(f"{zone_name} — {target_name}")
        self.source_view.setPlainText(source)
        self.translation_edit.setPlainText(translated)
        self.translation_edit.document().setModified(False)
        self.status_label.setText(
            "Edit the complete translation and apply it live, or select/type a term "
            "to save a reusable glossary entry."
        )
        return True

    def correction_saved(self, translated: str) -> None:
        self._original_translation = translated
        self.translation_edit.document().setModified(False)
        self.status_label.setText("Correction saved and applied to the overlay.")

    def glossary_saved(self, source_term: str, target_term: str) -> None:
        self.status_label.setText(
            f'Glossary saved: "{source_term}" → "{target_term}". '
            "Matching translations will refresh automatically."
        )

    def _request_correction(self) -> None:
        translated = self.translation_edit.toPlainText().strip()
        if self._zone_index < 0 or not self._source.strip() or not translated:
            self.status_label.setText("Source and corrected translation cannot be empty.")
            return
        self.correction_requested.emit(self._zone_index, self._source, translated)

    def _request_glossary(self) -> None:
        source_term = self.source_term_edit.text().strip()
        target_term = self.target_term_edit.text().strip()
        if not source_term or not target_term:
            self.status_label.setText("Enter both the source term and preferred term.")
            return
        self.glossary_requested.emit(source_term, target_term)

    def _reset_translation(self) -> None:
        self.translation_edit.setPlainText(self._original_translation)
        self.translation_edit.document().setModified(False)
        self.status_label.setText("Edit reset to the last displayed translation.")

    def _copy_source_selection(self) -> None:
        selected = self.source_view.textCursor().selectedText().strip()
        if selected:
            self.source_term_edit.setText(selected)

    def _copy_target_selection(self) -> None:
        selected = self.translation_edit.textCursor().selectedText().strip()
        if selected:
            self.target_term_edit.setText(selected)


