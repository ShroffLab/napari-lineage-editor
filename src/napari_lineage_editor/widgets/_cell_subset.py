from __future__ import annotations

import re
from typing import TYPE_CHECKING

from psygnal import Signal
from qtpy.QtWidgets import QCheckBox, QGroupBox, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# Pasted name lists: one name per line, or separated by commas, semicolons or tabs.
_NAME_SEPARATORS = re.compile(r"[,;\t\n\r]+")


def parse_names(text: str) -> list[str]:
    """Names pasted one per line, or separated by commas, semicolons or tabs.

    Surrounding whitespace and quotes are stripped from each name, and blanks dropped.
    """
    chunks = (chunk.strip().strip("\"'") for chunk in _NAME_SEPARATORS.split(text))
    return [chunk for chunk in chunks if chunk]


class CellSubsetWidget(QGroupBox):
    """A "Cell subset" box: paste cell names to highlight, optionally showing only them.

    Callers draw the subset themselves (e.g. a ringed points layer of the matching
    cells) and hide their full points layers while `show_only` is checked. Listen to
    `changed` (the pasted list was applied) and `show_only_changed`.

    Args:
        aliases: Maps one pasted name to the point names it may refer to (e.g. a cell
            name to its lineages, or alternative spellings). Each pasted name is also
            tried with spaces as underscores ("arc ant DL"), and split on whitespace if
            nothing matches (for space-separated lists). Defaults to the name itself.
    """

    changed = Signal()
    show_only_changed = Signal()

    def __init__(self, aliases: Callable[[str], Iterable[str]] | None = None) -> None:
        super().__init__("Cell subset")
        self._aliases = aliases if aliases is not None else (lambda name: [name])
        self._applied = ""

        self._text_edit = QPlainTextEdit()
        self._text_edit.setPlaceholderText("Cell names, one per line, e.g.\nMI\nm1DL\nI2L")
        self._text_edit.setMaximumHeight(90)
        self._text_edit.setToolTip(
            "Paste names one per line, or separated by commas, semicolons or tabs. "
            "Click Apply to highlight them."
        )
        apply_button = QPushButton("Apply")
        self.show_only = QCheckBox("Show only subset cells")
        self.show_only.setToolTip("Hide the full points layers, leaving just the subset")
        self._info = QLabel()
        self._info.setWordWrap(True)

        layout = QVBoxLayout()
        layout.addWidget(self._text_edit)
        layout.addWidget(apply_button)
        layout.addWidget(self._info)
        layout.addWidget(self.show_only)
        self.setLayout(layout)

        apply_button.clicked.connect(self._apply)
        self.show_only.toggled.connect(lambda _checked: self.show_only_changed.emit())

    @property
    def is_show_only(self) -> bool:
        return self.show_only.isChecked()

    def matching(self, point_names: Iterable[str]) -> set[str]:
        """Which of `point_names` the applied list refers to; reports misses in the box.

        Call with every point name currently loaded (e.g. across all points layers), so
        a pasted name is only reported missing if no layer has it.
        """
        available = set(point_names)
        found: set[str] = set()
        missing: list[str] = []
        tokens = parse_names(self._applied)
        for token in tokens:
            hits = self._resolve(token, available)
            if hits:
                found |= hits
            else:
                parts = token.split()
                part_hits = [self._resolve(part, available) for part in parts]
                if len(parts) > 1 and any(part_hits):
                    found.update(*part_hits)
                    missing += [p for p, h in zip(parts, part_hits, strict=True) if not h]
                else:
                    missing.append(token)
        if not tokens:
            self._info.setText("")
        else:
            info = f"{len(found)} cells found"
            if missing:
                info += f" · not found: {', '.join(missing)}"
            self._info.setText(info)
        return found

    def _resolve(self, token: str, available: set[str]) -> set[str]:
        candidates = {*self._aliases(token), *self._aliases(token.replace(" ", "_"))}
        return candidates & available

    def _apply(self) -> None:
        self._applied = self._text_edit.toPlainText()
        self.changed.emit()
