"""Interactively align a query point set onto a WormGUIDES embryo and match its pharynx cells.

The query ("Match from") is either the dataset 2 pharynx nucleus centers (Alyssa's
annotation) or another WormGUIDES embryo, restricted to the same region she annotated
(the pharyngeal target cells, the intestine and the anchors). The reference ("Match to")
is a WormGUIDES embryo. Each WormGUIDES embryo's timepoint can be picked within
±`WORMGUIDES_TIME_WINDOW` of its `WORMGUIDES_TIMES` default (only timepoints that have
every anchor cell).

Starts from a similarity fit to anchor cells -- by default five (hyp4, M4, int5L, int5R,
int9L), but the "Anchors" text box takes any (query point, reference point) pairs, one per
line (pasted, or added from dropdowns of the existing points; at least 3). Picking a query
point whose name is known fills in its reference point. Then it lets you nudge the
alignment by hand -- rotation about each axis, translation, overall scale, and a left/right
mirror -- while the matching of the remaining (non-anchor) query
points to the reference's target pharynx cells is recomputed live and drawn as lines from
each target cell to its match.

The reference intestine (lime) and the query's intestine points (green, vs. yellow for the
rest) are shown labeled, as a visual check on the alignment. Query points in the intestine
are left out of the matching, since the targets are all pharyngeal. Anchor cells that are
also targets (M4) aren't matched either.

Everything is shown in the reference's coordinates (lineage CSV pixels). Rotation and scale
adjustments pivot around the aligned query points' centroid, so they don't throw the cloud
off-screen.

The matching is either by nearest aligned position (Hungarian) or by neighbor distances
(FAQ, `match_neighbor_distance`, with the anchors as seeds -- plus, if "Use anterior arcade
seeds" is checked, the anterior arcade cells in `FAQ_EXTRA_SEEDS`, which are then pinned
rather than matched). FAQ only compares distances within each point set, so
rotation, shift and mirroring don't change which cells it pairs -- they only move where the
lines are drawn. Scale does matter for the log-compressed version.

The "Subset" section takes pasted lists of reference cells and query points (names or
lineages, one per line or comma/tab separated), drawn in their own ringed, labeled layers.
Two independent toggles use them: "Match only these cells" limits the matching to them --
any N reference cells against any M query points, intestine included -- and "Show only
subset cells" hides the full reference and query layers.

Match lines are colored by the query's own name for the matched point: green if it's the
target cell, red if it's a different cell, yellow if the point is unnamed. For Alyssa's
annotation, placeholders and tentative names (e.g. "MI_alt?") count as unnamed; for a
WormGUIDES query the names are its lineages, so green/red is the true accuracy.

    uv run --with-editable ../celegans-cell-id scripts/align_pharynx_to_wormguides.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import napari
import numpy as np
import pandas as pd
from celegans_cell_id import (
    PointSet,
    align_with_transform,
    load_lineage_to_name,
    match_closest_nodes,
    match_neighbor_distance,
    median_nn_spacing,
)
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QCompleter,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from scipy.spatial.transform import Rotation

from napari_lineage_editor.data import load_points, registry
from napari_lineage_editor.data._utils import to_local_path
from napari_lineage_editor.widgets import (
    NAME_TEXT_BLENDING,
    NameOffsetWidget,
    darker,
    parse_names,
)

if TYPE_CHECKING:
    from collections.abc import Callable

PHARYNX_REGISTRY = "janelia://nrs.hhmi.org/shroff/Pharynx_Project/celegans-pharynx-data-registry"
PHARYNX_SAMPLE = "sls267xoh15257-dataset-2-puma"
PHARYNX_POINTS_REP = "nuclei-centers-t7-jackrabbit"

WORMGUIDES_REGISTRY = "janelia://nrs.hhmi.org/shroff/Pharynx_Project/wormguides-data/registry"
WORMGUIDES_LINEAGE_NAME = "Corrected annotations"
# Best-matching timepoint per embryo, in the lineage editor's time convention.
WORMGUIDES_TIMES = {
    "wg-embryo-1-badger": 372,
    "wg-embryo-2-kestrel": 361,
    "wg-embryo-3-coot": 324,
}
# The timepoint pickers allow this many timepoints either side of `WORMGUIDES_TIMES`.
WORMGUIDES_TIME_WINDOW = 8

# (pharynx annotation name, WormGUIDES lineage) default anchor pairs for the initial fit.
# They can be changed in the widget; timepoints are only offered if they have all of these.
ANCHORS = [
    ("hyp4_ABarpapapa", "ABarpapapa"),  # hyp4 -- the lineage table has three hyp4s
    ("M4", "MSpaaaaaa"),
    ("int5L", "Ealpp"),
    ("int5R", "Earpp"),
    ("int9L", "Eplppp"),
]

# Extra known correspondences pinned as seeds for the FAQ matching only (on top of
# `ANCHORS`); not used for the alignment fit. Anterior arcade cells: a dorsal-left /
# dorsal-right / ventral triangle at the front of the pharynx.
FAQ_EXTRA_SEEDS = [
    ("arc_ant_DL", "ABalpaappaa"),
    ("arc_ant_DR", "ABaraaapppa"),
    ("arc_ant_V", "ABalpapaapa"),
]

# WormGUIDES cells to match (lineage-table names, spaces as underscores).
TARGET_CELLS = [
    "e3VL", "m2VL", "m1VL", "m2L", "MCL", "arc_post_DL", "e2DL", "mc1DL", "m3L", "arc_ant_DL",
    "arc_post_VL", "RIPL", "arc_ant_V", "I2L", "e2V", "mc3V", "I1L", "mc1V", "m3VL", "e1VL",
    "m1L", "e1VR", "m1R", "e1D", "arc_post_DR", "e2DR", "mc1DR", "m4R", "arc_post_D",
    "arc_post_VR", "arc_ant_DR", "e3D", "m1DL", "m2DL", "mc2DL", "NSML", "m5L", "M2L", "M3L",
    "MI", "m1DR", "m2DR", "mc2DR", "NSMR", "m5R", "M2R", "M3R", "e3VR", "m2VR", "m1VR",
    "m2R", "m3R", "MCR", "I2R", "arc_post_V", "I5", "I1R", "mc2V", "m3VR", "RIPR",
    # The MS-derived pharyngeal muscles are named "pm..." in the lineage table (e.g. pm4DL).
    "GLRDL", "GLRDR", "I3", "g1P", "pm4DL", "I4", "pm5DL", "pm7D", "pm3DL", "pm4L",
    "mc3DL", "pm8", "vpi3D", "pm4VL", "g1AL", "pm7VL", "g2L", "pm6VL", "vpi2DL", "vpi2V",
    "vpi3V", "GLRL", "GLRVL", "M4", "pm3DR", "pm4DR", "I6", "pm5VL", "M5", "pm5DR",
    "pm6D", "M1", "mc3DR", "vpi1", "pm4VR", "pm5VR", "g1AR", "pm7VR", "g2R", "pm6VR",
    "vpi2DR", "GLRR", "GLRVR",
]  # fmt: skip

_ALYSSA_SOURCE = "Alyssa's pharynx annotation (dataset 2)"

_POINT_SIZE = 5
# Outline rings (anchors, subsets) sit just around their point.
_RING_SIZE = _POINT_SIZE * 1.25
_NAME_OFFSET = 5.0
_TEXT_SIZE = 8

_METHOD_NEAREST = "Nearest position (Hungarian)"
_METHOD_FAQ = "Neighbor distances (FAQ)"
_METHOD_FAQ_LOG = "Neighbor distances, log-compressed (FAQ)"

_TARGET_COLOR = "cyan"
# Match lines, by whether the query's own name for the matched point agrees with the target.
_MATCH_UNNAMED_COLOR = "yellow"
_MATCH_AGREES_COLOR = "green"
_MATCH_DISAGREES_COLOR = "red"
# Alyssa's placeholders for points she hasn't named, e.g. "A601", "Unsure_13".
_UNNAMED_POINT = re.compile(r"^(A\d+|Unsure_\d+)$")
_REF_INTESTINE_COLOR = "lime"
_QUERY_POINT_COLOR = "yellow"
_QUERY_INTESTINE_POINT_COLOR = "green"
_REF_SUBSET_COLOR = "magenta"
_QUERY_SUBSET_COLOR = "white"

_MATCH_COLUMNS = [
    "cell", "lineage", "query_point", "query_label", "query_name_agrees", "distance",
    "distance_over_nn_spacing",
]  # fmt: skip


@dataclass
class QuerySource:
    """A point set to align onto the reference embryo and match to its target cells."""

    points: PointSet
    anchors: list[tuple[str, str]]
    """(query point name, reference lineage) pairs for the alignment fit."""
    faq_seeds: list[tuple[str, str]]
    """Extra (query point name, reference lineage) seeds for FAQ only."""
    intestine_names: set[str]
    """Query points in the intestine; shown in green and left out of the matching."""
    labels: list[str]
    """Display label per point, in `points.names` order."""
    cell_name: Callable[[str], str | None]
    """The query's own identity for a point, spelled like `TARGET_CELLS`; None if unnamed."""
    ref_lineage: Callable[[str], str | None]
    """The reference lineage a query point is known to be, if any (to prefill anchors)."""
    units: str
    """Units of `points`, for the fit-scale readout."""


def _intestine() -> dict[str, str]:
    """`{lineage: cell name}` for every intestinal cell in the lineage table."""
    table = load_lineage_to_name()
    rows = table[table["tissue_types"].apply(lambda types: "Intestinal" in types)]
    return dict(zip(rows["lineage"], rows["name"], strict=True))


def _alyssa_cell_name(name: str) -> str | None:
    """Alyssa's name for a pharynx point, spelled like `TARGET_CELLS`; `None` if unnamed.

    Placeholders (`_UNNAMED_POINT`) and tentative names (containing "?", e.g. "MI_alt?") count
    as unnamed. She writes the MS-derived pharyngeal muscles without the "p" the lineage table
    uses (`m4DL` for `pm4DL`), so those get it added.
    """
    if _UNNAMED_POINT.match(name) or "?" in name:
        return None
    if name not in TARGET_CELLS and f"p{name}" in TARGET_CELLS:
        return f"p{name}"
    return name


def _name_to_lineage() -> dict[str, str]:
    """`{cell name: lineage}` (spaces as underscores) for names with exactly one lineage."""
    table = load_lineage_to_name().drop_duplicates(subset=["lineage", "name"])
    names = table["name"].str.replace(" ", "_")
    unique = ~names.duplicated(keep=False)
    return dict(zip(names[unique], table["lineage"][unique], strict=True))


def _lineage_names() -> dict[str, str]:
    """`{lineage: cell name}` (spaces as underscores) for every lineage in the table."""
    table = load_lineage_to_name()
    return dict(zip(table["lineage"], table["name"].str.replace(" ", "_"), strict=True))


def _lineage_label(lineage: str, name: str) -> str:
    """Display label for a lineage, e.g. "M4 (MSpaaaaaa)", or just the lineage if unnamed."""
    return lineage if name == lineage else f"{name} ({lineage})"


_RECORD_SEPARATORS = re.compile(r"[;\n\r]+")
_PAIR_SEPARATOR = re.compile(r"\s*(?:→|->|=>|\t|,|:)\s*")


def _parse_pairs(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Anchor pairs, one per line (or `;`-separated), as (query, reference) tokens.

    Each record is split on →, ->, =>, tab, comma or colon, else on whitespace if that gives
    exactly two names. A single name is used for both sides. Returns the pairs and the
    records that couldn't be split into one or two names.
    """
    pairs, bad = [], []
    for record in _RECORD_SEPARATORS.split(text):
        record = record.strip()
        if not record:
            continue
        parts = [part.strip().strip("\"'") for part in _PAIR_SEPARATOR.split(record)]
        parts = [part for part in parts if part]
        if len(parts) == 1 and len(parts[0].split()) == 2:
            parts = parts[0].split()
        if len(parts) == 1:
            parts = parts * 2
        if len(parts) == 2:
            pairs.append((parts[0], parts[1]))
        else:
            bad.append(record)
    return pairs, bad


def _resolve_names(
    tokens: list[str], lookup: Callable[[str], str | None]
) -> tuple[list[str], list[str]]:
    """Look up each pasted token; returns (resolved names, deduplicated, in order; misses).

    A token is tried as is, then with spaces as underscores ("arc ant DL"), then split on
    whitespace (for space-separated lists).
    """
    found: dict[str, None] = {}
    missing = []
    for token in tokens:
        name = lookup(token) or lookup(token.replace(" ", "_"))
        if name is not None:
            found[name] = None
            continue
        parts = token.split()
        if len(parts) < 2:
            missing.append(token)
            continue
        part_found, part_missing = _resolve_names(parts, lookup)
        found.update(dict.fromkeys(part_found))
        missing.extend(part_missing)
    return list(found), missing


def _match_color(query_name: str | None, cell: str) -> str:
    if query_name is None:
        return _MATCH_UNNAMED_COLOR
    return _MATCH_AGREES_COLOR if query_name == cell else _MATCH_DISAGREES_COLOR


def _target_lineages() -> dict[str, str]:
    """`{lineage: cell name}` for every target cell (each must map to exactly one lineage)."""
    table = load_lineage_to_name()
    table["cell"] = table["name"].str.replace(" ", "_")
    out = {}
    for cell in TARGET_CELLS:
        rows = table[table["cell"] == cell]
        if len(rows) != 1:
            raise ValueError(f"{cell!r} maps to {len(rows)} lineages in the lineage table")
        out[rows["lineage"].iloc[0]] = cell
    return out


def _load_pharynx() -> PointSet:
    """The pharynx points, in micrometers (x, y, z), named as in the annotation CSV."""
    reg = registry(PHARYNX_REGISTRY)
    rep = reg.load_representation(PHARYNX_SAMPLE, PHARYNX_POINTS_REP)
    image = reg.load_representation(PHARYNX_SAMPLE, rep.depends_on[0])
    df = load_points(rep, reg.path)
    voxel_size_xyz = np.array(image.metadata.voxel_size_zyx)[::-1]
    positions = df[["x", "y", "z"]].to_numpy(dtype=float) * voxel_size_xyz
    return PointSet(list(df["cell_name"]), positions)


def _load_wormguides() -> dict[str, dict[int, PointSet]]:
    """Each embryo's named nuclei, keyed by lineage, (x, y, z), at each timepoint within
    `WORMGUIDES_TIME_WINDOW` of its `WORMGUIDES_TIMES` timepoint (registry time convention).

    Timepoints missing any anchor cell are left out (e.g. Embryo 2 after t361, where only
    unlinked, unnamed detections remain), since the fit needs every anchor.
    """
    anchor_lineages = {r for _, r in ANCHORS}
    reg = registry(WORMGUIDES_REGISTRY)
    embryos: dict[str, dict[int, PointSet]] = {}
    for sample_id, base_time in WORMGUIDES_TIMES.items():
        (rep,) = reg.find_representations_by_name(sample_id, WORMGUIDES_LINEAGE_NAME)
        df = pd.read_csv(to_local_path(rep.path, reg.path))
        times = df["time"] + rep.metadata.time_offset
        embryos[sample_id] = {}
        window = range(base_time - WORMGUIDES_TIME_WINDOW, base_time + WORMGUIDES_TIME_WINDOW + 1)
        for time in window:
            at_time = df[times == time]
            if anchor_lineages <= set(at_time["cell_name"]):
                embryos[sample_id][time] = PointSet(
                    list(at_time["cell_name"]), at_time[["x", "y", "z"]].to_numpy(dtype=float)
                )
    return embryos


def _alyssa_source(
    pharynx: PointSet, intestine: dict[str, str], name_to_lineage: dict[str, str]
) -> QuerySource:
    known = dict([*ANCHORS, *FAQ_EXTRA_SEEDS])

    def ref_lineage(name: str) -> str | None:
        if name in known:
            return known[name]
        cell = _alyssa_cell_name(name)
        return None if cell is None else name_to_lineage.get(cell)

    return QuerySource(
        points=pharynx,
        anchors=ANCHORS,
        faq_seeds=FAQ_EXTRA_SEEDS,
        intestine_names=set(intestine.values()) & set(pharynx.names),
        labels=list(pharynx.names),
        cell_name=_alyssa_cell_name,
        ref_lineage=ref_lineage,
        units="µm",
    )


def _wormguides_source(
    embryo: PointSet, target_lineages: dict[str, str], intestine: dict[str, str]
) -> QuerySource:
    """A WormGUIDES embryo as the query, limited to the region Alyssa annotated.

    Points are keyed by lineage, so anchors and seeds are the same lineage on both sides,
    and each point's own identity is its target cell name.
    """
    anchors = [(r, r) for _, r in ANCHORS]
    keep = set(target_lineages) | set(intestine) | {r for _, r in anchors}
    points = embryo.filter_to(keep)
    return QuerySource(
        points=points,
        anchors=anchors,
        faq_seeds=[(r, r) for _, r in FAQ_EXTRA_SEEDS],
        intestine_names=set(intestine) & set(points.names),
        labels=[target_lineages.get(n) or intestine.get(n, n) for n in points.names],
        cell_name=lambda lineage: target_lineages.get(lineage, lineage),
        ref_lineage=lambda lineage: lineage,
        units="px",
    )


def _name_text(point_color: str) -> dict:
    """Name labels in a darker shade of their points' color, drawn over the points."""
    return {
        "string": "{name}",
        "color": darker(point_color),
        "size": _TEXT_SIZE,
        "blending": NAME_TEXT_BLENDING,
    }


def _zyx(xyz: np.ndarray) -> np.ndarray:
    """napari wants (z, y, x)."""
    return xyz[:, ::-1]


def _spinbox(low: float, high: float, step: float, value: float = 0.0, decimals: int = 1):
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setDecimals(decimals)
    box.setValue(value)
    box.setKeyboardTracking(False)  # update on commit/arrow, not every typed digit
    return box


def _time_box() -> QSpinBox:
    box = QSpinBox()
    box.setKeyboardTracking(False)  # update on commit/arrow, not every typed digit
    box.setToolTip(f"WormGUIDES timepoint, within ±{WORMGUIDES_TIME_WINDOW} of the default")
    return box


def _point_combo() -> QComboBox:
    """A combo of point names, searchable by typing any part of the label."""
    box = QComboBox()
    box.setEditable(True)
    box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
    box.completer().setFilterMode(Qt.MatchFlag.MatchContains)
    box.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(12)
    return box


def _fill_combo(box: QComboBox, items: list[tuple[str, str]], current: str | None) -> None:
    """Replace `box`'s (name, label) items, keeping `current` selected, without emitting.

    If `current` isn't among `items` it's kept anyway, marked as missing, so a choice survives
    e.g. switching to a timepoint without that cell and back.
    """
    box.blockSignals(True)
    box.clear()
    for name, label in items:
        box.addItem(label, name)
    if current is not None:
        index = box.findData(current)
        if index < 0:
            box.addItem(f"{current} (missing)", current)
            index = box.count() - 1
        box.setCurrentIndex(index)
    else:
        box.setCurrentIndex(-1)
    box.blockSignals(False)


class CollapsibleSection(QWidget):
    """A titled section whose body folds away when its header is clicked."""

    def __init__(self, title: str, widgets: list[QWidget], expanded: bool = True) -> None:
        super().__init__()
        self._title = title
        self.header = QToolButton()
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self.body = QFrame()
        self.body.setFrameShape(QFrame.Shape.StyledPanel)
        body_layout = QVBoxLayout()
        for widget in widgets:
            body_layout.addWidget(widget)
        self.body.setLayout(body_layout)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.header)
        layout.addWidget(self.body)
        self.setLayout(layout)

        self.header.toggled.connect(self._set_expanded)
        self._set_expanded(expanded)
        self.set_title_suffix("")

    def set_title_suffix(self, suffix: str) -> None:
        """Show e.g. a state like "(on)" after the title, visible even when collapsed."""
        self.header.setText(f"{self._title} {suffix}".strip())

    def _set_expanded(self, expanded: bool) -> None:
        self.body.setVisible(expanded)
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)


class AnchorEditor(QWidget):
    """Anchor (query point, reference point) pairs as editable text, one pair per line.

    Pairs can be pasted (e.g. "M4 → MSpaaaaaa", see `_parse_pairs`) or added from the two
    dropdowns, where choosing a query point fills in the reference point it's known to be, if
    any (via the `suggest` callback passed to `set_query`). Typed edits take effect on
    "Apply"; "Add" and "Default anchors" apply right away. Emits `changed` when applied.
    """

    changed = Signal()

    def __init__(self, ref_token: Callable[[str], str]) -> None:
        super().__init__()
        self._ref_token = ref_token
        self._query_token: Callable[[str], str] = lambda name: name
        self._suggest: Callable[[str], str | None] = lambda _: None
        self._defaults: list[tuple[str, str]] = []
        self._applied = ""

        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText("One pair per line, e.g.\nM4 → MSpaaaaaa\nint5L, Ealpp")
        self.text_edit.setMaximumHeight(110)
        self.text_edit.setToolTip(
            "One anchor per line: query point, then reference cell, separated by →, ->, tab, "
            "comma or colon (or a space). A single name means the same cell on both sides. "
            "Cell names or lineages both work. Lines can also be separated by semicolons, so "
            'an exported "anchors" column pastes straight in.'
        )
        self.query_box, self.ref_box = _point_combo(), _point_combo()
        add_button = QPushButton("Add")
        add_button.setToolTip("Append the pair picked in the dropdowns")
        apply_button = QPushButton("Apply")
        default_button = QPushButton("Default anchors")
        self.info = QLabel()
        self.info.setWordWrap(True)

        add_row = QHBoxLayout()
        add_row.addWidget(self.query_box, 1)
        add_row.addWidget(QLabel("→"))
        add_row.addWidget(self.ref_box, 1)
        add_row.addWidget(add_button)
        buttons = QHBoxLayout()
        buttons.addWidget(apply_button)
        buttons.addWidget(default_button)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Anchors (query → reference)"))
        layout.addWidget(self.text_edit)
        layout.addLayout(add_row)
        layout.addLayout(buttons)
        layout.addWidget(self.info)
        self.setLayout(layout)

        self.query_box.currentIndexChanged.connect(self._on_query_picked)
        add_button.clicked.connect(self._add_picked)
        apply_button.clicked.connect(self._apply)
        default_button.clicked.connect(lambda: self.set_anchors(self._defaults, emit=True))

    @property
    def applied(self) -> tuple[list[tuple[str, str]], list[str]]:
        """The applied (query token, reference token) pairs, and any unparsable lines."""
        return _parse_pairs(self._applied)

    def set_query(
        self,
        items: list[tuple[str, str]],
        suggest: Callable[[str], str | None],
        query_token: Callable[[str], str],
        defaults: list[tuple[str, str]],
    ) -> None:
        """Set the query's (name, label) dropdown choices, the reference suggestion, how a
        query point is written in the text, and the default anchors."""
        self._suggest = suggest
        self._query_token = query_token
        self._defaults = defaults
        _fill_combo(self.query_box, items, None)

    def set_reference(self, items: list[tuple[str, str]]) -> None:
        """Set the reference's (name, label) dropdown choices."""
        _fill_combo(self.ref_box, items, self.ref_box.currentData())

    def set_anchors(self, pairs: list[tuple[str, str]], emit: bool = False) -> None:
        """Replace the text with (query name, reference lineage) `pairs`, and apply it."""
        self.text_edit.setPlainText("\n".join(self._line(q, r) for q, r in pairs))
        self._apply(emit=emit)

    def _line(self, query: str, ref: str) -> str:
        return f"{self._query_token(query)} → {self._ref_token(ref)}"

    def _on_query_picked(self) -> None:
        query = self.query_box.currentData()
        suggestion = None if query is None else self._suggest(query)
        if suggestion is not None and self.ref_box.findData(suggestion) >= 0:
            self.ref_box.setCurrentIndex(self.ref_box.findData(suggestion))

    def _add_picked(self) -> None:
        query, ref = self.query_box.currentData(), self.ref_box.currentData()
        if query is None or ref is None:
            return
        text = self.text_edit.toPlainText().rstrip("\n")
        self.text_edit.setPlainText(f"{text}\n{self._line(query, ref)}".lstrip("\n"))
        self._apply()

    def _apply(self, emit: bool = True) -> None:
        self._applied = self.text_edit.toPlainText()
        if emit:
            self.changed.emit()


class SubsetEditor(QWidget):
    """Fields for pasting a subset of reference cells and query points.

    The subset is always drawn in its own layers. Two independent toggles use it: "Match only
    these cells" limits the matching to it, and "Show only subset cells" hides the full point
    layers. The pasted lists take effect on "Apply"; `changed` is emitted then and when the
    matching toggle flips, and `visibility_changed` when "Show only subset cells" flips.
    """

    changed = Signal()
    visibility_changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.enabled = QCheckBox("Match only these cells")
        self.setToolTip(
            "Paste names one per line, or separated by commas, semicolons or tabs. Cell names "
            '(e.g. MI, m4DL / pm4DL) or lineages both work. With "Match only these cells", '
            'only these are matched (the anchors stay pinned for the fit); "Show only subset '
            "cells\" just changes what's drawn."
        )
        self.reference_edit = QPlainTextEdit()
        self.reference_edit.setPlaceholderText("Reference cells, e.g.\nMI\nm1DL\nI2L")
        self.query_edit = QPlainTextEdit()
        self.query_edit.setPlaceholderText("Query points, e.g.\nA601\nm1DL\nUnsure_13")
        for edit in (self.reference_edit, self.query_edit):
            edit.setMaximumHeight(90)
        self.apply_button = QPushButton("Apply")
        self.show_only = QCheckBox("Show only subset cells")
        self.info = QLabel()
        self.info.setWordWrap(True)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Reference cells"))
        layout.addWidget(self.reference_edit)
        layout.addWidget(QLabel("Query points"))
        layout.addWidget(self.query_edit)
        layout.addWidget(self.apply_button)
        layout.addWidget(self.info)
        layout.addWidget(self.enabled)
        layout.addWidget(self.show_only)
        self.setLayout(layout)

        self._applied = ("", "")
        self.apply_button.clicked.connect(self._apply)
        self.enabled.toggled.connect(lambda _checked: self.changed.emit())
        self.show_only.toggled.connect(lambda _checked: self.visibility_changed.emit())

    @property
    def applied(self) -> tuple[list[str], list[str]]:
        """The applied (reference, query) name tokens."""
        return parse_names(self._applied[0]), parse_names(self._applied[1])

    def is_on(self) -> bool:
        """Whether the matching is limited to the subset."""
        return self.enabled.isChecked()

    def _apply(self) -> None:
        self._applied = (self.reference_edit.toPlainText(), self.query_edit.toPlainText())
        self.changed.emit()


class AlignPharynxWidget(QWidget):
    def __init__(self, viewer: napari.Viewer) -> None:
        super().__init__()
        self.viewer = viewer
        self.pharynx = _load_pharynx()
        self.embryos = _load_wormguides()
        self.target_lineages = _target_lineages()
        self.intestine = _intestine()
        self.name_to_lineage = _name_to_lineage()
        self.lineage_names = _lineage_names()
        self.matches = pd.DataFrame()
        self.anchor_rows = pd.DataFrame()
        """One row per anchor pair, in the same columns as `self.matches` (for export)."""
        self.anchors: list[tuple[str, str]] = []
        """The anchor pairs used in the current fit (the editor's, present in both sets)."""
        self.subset_lists: tuple[list[str], list[str]] = ([], [])
        """The resolved pasted subset (reference lineages, query points); drawn always."""
        self.subset: tuple[list[str], list[str]] | None = None
        """`subset_lists` if the matching is limited to it, else None."""

        # --- controls
        self.query_combo = QComboBox()
        self.query_combo.addItems([_ALYSSA_SOURCE, *WORMGUIDES_TIMES])
        self.query_time_box = _time_box()
        self.embryo_combo = QComboBox()
        self.embryo_combo.addItems(list(WORMGUIDES_TIMES))
        self.time_box = _time_box()

        self.mirror = QCheckBox("Mirror query (flip x) before fitting")
        self.anchor_editor = AnchorEditor(ref_token=self._ref_token)
        self.subset_editor = SubsetEditor()
        self.method_combo = QComboBox()
        self.method_combo.addItems([_METHOD_NEAREST, _METHOD_FAQ, _METHOD_FAQ_LOG])
        self.method_combo.setToolTip(
            "Nearest position: Hungarian matching on aligned positions.\n"
            "Neighbor distances (FAQ): matches cells whose distances to their neighbors agree, "
            "with the anchors (and optionally the anterior arcade cells) as seeds. Ignores "
            "rotation, shift and mirroring."
        )
        self.arcade_seeds = QCheckBox("Use anterior arcade seeds (FAQ)")
        self.arcade_seeds.setChecked(True)
        self.arcade_seeds.setEnabled(self.method_combo.currentText() != _METHOD_NEAREST)
        self.arcade_seeds.setToolTip(
            "Also pin these known pairs as FAQ seeds (not used for the alignment fit), to "
            "constrain the front of the pharynx. Pinned cells aren't matched or reported.\n"
            + "\n".join(f"{q} → {r}" for q, r in FAQ_EXTRA_SEEDS)
        )
        self.rotation = [_spinbox(-180, 180, 2.0) for _ in range(3)]
        self.translation = [_spinbox(-500, 500, 2.0) for _ in range(3)]
        self.scale = _spinbox(0.2, 5.0, 0.02, value=1.0, decimals=3)

        adjust_form = QWidget()
        form = QFormLayout()
        for axis, box in zip("xyz", self.rotation, strict=True):
            form.addRow(f"Rotate about {axis} (deg)", box)
        for axis, box in zip("xyz", self.translation, strict=True):
            form.addRow(f"Shift {axis} (px)", box)
        form.addRow("Scale ×", self.scale)  # noqa: RUF001
        adjust_form.setLayout(form)

        self.reset_button = QPushButton("Reset to anchor fit")
        self.export_button = QPushButton("Export matches…")
        self.export_names_button = QPushButton("Export name check (manual vs WormGUIDES)…")
        self.export_names_button.setToolTip(
            "CSV with one row per match: manual id (the query's label for the point), "
            "wormguides id (the matched target cell), and match: yes / no / uncertain "
            "(uncertain = the query point is unnamed or tentatively named). The anchor pairs "
            "are listed first, with match = anchor."
        )
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.name_offset_widget = NameOffsetWidget(magnitude=_NAME_OFFSET)

        self.subset_section = CollapsibleSection("Subset", [self.subset_editor], expanded=False)
        sections = [
            CollapsibleSection(
                "Datasets",
                [
                    QLabel("Match from"), self.query_combo,
                    QLabel("Match from: timepoint (WormGUIDES only)"), self.query_time_box,
                    QLabel("Match to: WormGUIDES embryo"), self.embryo_combo,
                    QLabel("Match to: timepoint"), self.time_box,
                ],
            ),
            CollapsibleSection("Anchor fit", [self.mirror, self.anchor_editor]),
            CollapsibleSection("Matching", [self.method_combo, self.arcade_seeds]),
            self.subset_section,
            CollapsibleSection(
                "Manual adjustment (relative to anchor fit)",
                [adjust_form, self.reset_button],
                expanded=False,
            ),
        ]  # fmt: skip

        layout = QVBoxLayout()
        for section in sections:
            layout.addWidget(section)
        layout.addWidget(self.export_button)
        layout.addWidget(self.export_names_button)
        layout.addWidget(self.status)
        layout.addWidget(self.name_offset_widget)
        layout.addStretch()
        self.setLayout(layout)

        # --- layers (filled in by _build_query and _on_reference_changed)
        self.ref_context_layer = viewer.add_points(
            np.zeros((0, 3)), name="Reference (other)", size=_POINT_SIZE / 2,
            face_color="gray", opacity=0.4,
        )  # fmt: skip
        self.ref_target_layer = viewer.add_points(
            np.zeros((0, 3)), name="Reference targets", size=_POINT_SIZE,
            face_color=_TARGET_COLOR, features={"name": np.array([], dtype=str)},
            text=_name_text(_TARGET_COLOR),
        )  # fmt: skip
        self.ref_intestine_layer = viewer.add_points(
            np.zeros((0, 3)), name="Reference intestine", size=_POINT_SIZE,
            face_color=_REF_INTESTINE_COLOR, features={"name": np.array([], dtype=str)},
            text=_name_text(_REF_INTESTINE_COLOR),
        )  # fmt: skip
        self.ref_anchor_layer = viewer.add_points(
            np.zeros((0, 3)), name="Reference anchors", size=_RING_SIZE,
            face_color="transparent", border_color="red", border_width=0.3,
        )  # fmt: skip
        self.query_layer = viewer.add_points(
            np.zeros((0, 3)), name="Query (aligned)", size=_POINT_SIZE,
            face_color=_QUERY_POINT_COLOR, features={"name": np.array([], dtype=str)},
            text=_name_text(_QUERY_POINT_COLOR),
        )  # fmt: skip
        self.query_anchor_layer = viewer.add_points(
            np.zeros((0, 3)), name="Query anchors", size=_RING_SIZE,
            face_color="transparent", border_color="orange", border_width=0.3,
        )  # fmt: skip
        self.ref_subset_layer = viewer.add_points(
            np.zeros((0, 3)), name="Subset: reference", size=_RING_SIZE,
            face_color="transparent", border_color=_REF_SUBSET_COLOR, border_width=0.25,
            features={"name": np.array([], dtype=str)},
            text=_name_text(_REF_SUBSET_COLOR),
            visible=False,
        )  # fmt: skip
        self.query_subset_layer = viewer.add_points(
            np.zeros((0, 3)), name="Subset: query", size=_RING_SIZE,
            face_color="transparent", border_color=_QUERY_SUBSET_COLOR, border_width=0.25,
            features={"name": np.array([], dtype=str)},
            text=_name_text(_QUERY_SUBSET_COLOR),
            visible=False,
        )  # fmt: skip
        self.match_layer = viewer.add_vectors(
            np.zeros((0, 2, 3)), name="Matches", edge_width=0.5, edge_color="white",
            vector_style="line",
        )  # fmt: skip
        self._apply_text_offsets()

        # --- signals
        self.query_combo.currentTextChanged.connect(self._on_query_changed)
        self.query_time_box.valueChanged.connect(self._on_query_time_changed)
        self.embryo_combo.currentTextChanged.connect(self._on_embryo_changed)
        self.time_box.valueChanged.connect(self._on_reference_changed)
        self.mirror.toggled.connect(self._refit)
        self.anchor_editor.changed.connect(self._refit)
        self.subset_editor.changed.connect(self._refit)
        self.subset_editor.visibility_changed.connect(self._apply_subset_visibility)
        self.method_combo.currentTextChanged.connect(self._on_method_changed)
        self.arcade_seeds.toggled.connect(self._update)
        for box in [*self.rotation, *self.translation, self.scale]:
            box.valueChanged.connect(self._update)
        self.reset_button.clicked.connect(self._reset_adjustments)
        self.export_button.clicked.connect(self._export)
        self.export_names_button.clicked.connect(self._export_name_check)
        self.name_offset_widget.changed.connect(self._apply_text_offsets)

        # The query has to exist before the reference's first fit.
        self._reset_time_box(self.query_time_box, None)
        self._build_query(reset_anchors=True)
        self._on_embryo_changed(self.embryo_combo.currentText())
        viewer.reset_view()

    # ----- data

    @property
    def reference(self) -> PointSet:
        return self.embryos[self.embryo_combo.currentText()][self.time_box.value()]

    def _reset_time_box(self, box: QSpinBox, sample_id: str | None) -> None:
        """Set `box` to `sample_id`'s timepoint range and default, without emitting a change.

        `sample_id=None` (Alyssa's annotation has no timepoint) disables the box instead.
        """
        box.blockSignals(True)
        box.setEnabled(sample_id is not None)
        if sample_id is not None:
            times = sorted(self.embryos[sample_id])
            box.setRange(times[0], times[-1])
            box.setValue(WORMGUIDES_TIMES[sample_id])
        box.blockSignals(False)

    def _on_query_changed(self, text: str) -> None:
        self._reset_time_box(self.query_time_box, None if text == _ALYSSA_SOURCE else text)
        self._build_query(reset_anchors=True)
        self._refit()

    def _on_query_time_changed(self) -> None:
        self._build_query(reset_anchors=False)
        self._refit()

    def _build_query(self, reset_anchors: bool) -> None:
        """Set `self.query` from the "Match from" controls, and its layer's labels and colors.

        Also updates the anchor editor's query choices, resetting it to the query's default
        anchors if `reset_anchors` (on switching source; kept when only the timepoint changes).
        """
        text = self.query_combo.currentText()
        if text == _ALYSSA_SOURCE:
            self.query = _alyssa_source(self.pharynx, self.intestine, self.name_to_lineage)
        else:
            embryo = self.embryos[text][self.query_time_box.value()]
            self.query = _wormguides_source(embryo, self.target_lineages, self.intestine)
        # Positions are filled in by `_update`; the count must match now so features attach.
        self.query_layer.data = np.zeros((len(self.query.points.names), 3))
        self.query_layer.features = {"name": np.array(self.query.labels)}
        self.query_layer.face_color = [
            _QUERY_INTESTINE_POINT_COLOR
            if name in self.query.intestine_names
            else _QUERY_POINT_COLOR
            for name in self.query.points.names
        ]
        items = sorted(
            (
                (name, name if label == name else f"{label} ({name})")
                for name, label in zip(self.query.points.names, self.query.labels, strict=True)
            ),
            key=lambda item: item[1].lower(),
        )
        self.query_aliases = self._build_query_aliases()
        self.anchor_editor.set_query(
            items, self.query.ref_lineage, self._query_token, self.query.anchors
        )
        if reset_anchors:
            self.anchor_editor.set_anchors(self.query.anchors)

    def _on_embryo_changed(self, sample_id: str) -> None:
        """Reset the reference timepoint to the new embryo's default and range, then rebuild."""
        self._reset_time_box(self.time_box, sample_id)
        self._on_reference_changed()

    def _on_reference_changed(self) -> None:
        """Rebuild the layers and targets for the current reference embryo and timepoint."""
        ref = self.reference
        intestine = {n: self.intestine[n] for n in ref.names if n in self.intestine}
        self.anchor_editor.set_reference(
            sorted(
                ((n, _lineage_label(n, self.lineage_names.get(n, n))) for n in ref.names),
                key=lambda item: item[1].lower(),
            )
        )

        # Targets and the whole intestine labeled; the rest gray.
        shown = set(self.target_lineages) | set(intestine)
        self.ref_context_layer.data = _zyx(
            ref.positions[[i for i, n in enumerate(ref.names) if n not in shown]]
        )
        targets = ref.filter_to(set(self.target_lineages))
        self.ref_target_layer.data = _zyx(targets.positions)
        self.ref_target_layer.features = {"name": [self.target_lineages[n] for n in targets.names]}
        ref_intestine = ref.filter_to(set(intestine))
        self.ref_intestine_layer.data = _zyx(ref_intestine.positions)
        self.ref_intestine_layer.features = {"name": [intestine[n] for n in ref_intestine.names]}
        self.spacing = median_nn_spacing(ref.positions)
        self._refit()

    def _build_query_aliases(self) -> dict[str, str]:
        """Query point by its own name, else display label, else cell name (first wins)."""
        aliases: dict[str, str] = {}
        names, labels = self.query.points.names, self.query.labels
        for alias_list in (names, labels, [self.query.cell_name(n) for n in names]):
            for alias, name in zip(alias_list, names, strict=True):
                if alias is not None:
                    aliases.setdefault(alias, name)
        return aliases

    def _query_lookup(self, token: str) -> str | None:
        """The query point a pasted name refers to, if any (also tries "p" + name)."""
        for candidate in (token, token.replace(" ", "_")):
            name = self.query_aliases.get(candidate) or self.query_aliases.get(f"p{candidate}")
            if name is not None:
                return name
        return None

    def _ref_lookup(self, token: str) -> str | None:
        """The current reference lineage a pasted name refers to: a lineage, a cell name, or
        Alyssa's spelling without the "p" (m4DL for pm4DL)."""
        ref_names = set(self.reference.names)
        lookup = self.name_to_lineage
        for candidate in (token, token.replace(" ", "_")):
            for name in (candidate, lookup.get(candidate), lookup.get(f"p{candidate}")):
                if name in ref_names:
                    return name
        return None

    def _query_token(self, name: str) -> str:
        """How a query point is written in the anchor text: its label if that's unambiguous."""
        label = self.query.labels[self.query.points.get_idx(name)]
        return label if self.query_aliases.get(label) == name else name

    def _ref_token(self, lineage: str) -> str:
        """How a reference lineage is written in the anchor text: its cell name if unique."""
        name = self.lineage_names.get(lineage)
        return name if name and self.name_to_lineage.get(name) == lineage else lineage

    def _valid_anchors(self) -> list[tuple[str, str]]:
        """The editor's applied anchors resolved to (query point, reference lineage), present
        in both point sets, each point used at most once. Reports problems under the editor.

        A reference name that can't be found falls back to the query point's known lineage,
        so a single name (e.g. "hyp4_ABarpapapa") works for Alyssa's named points.
        """
        pairs, unparsed = self.anchor_editor.applied
        used_query, used_ref, valid, problems = set(), set(), [], []
        for q_token, r_token in pairs:
            q = self._query_lookup(q_token)
            r = self._ref_lookup(r_token)
            if r is None and q is not None:
                known = self.query.ref_lineage(q)
                r = known if known in set(self.reference.names) else None
            if q is None or r is None:
                missing = [t for t, found in ((q_token, q), (r_token, r)) if found is None]
                problems.append(f"{q_token} → {r_token} (not found: {', '.join(missing)})")
            elif q in used_query or r in used_ref:
                problems.append(f"{q_token} → {r_token} (point already used)")
            else:
                valid.append((q, r))
                used_query.add(q)
                used_ref.add(r)
        problems += [f"{line} (couldn't read)" for line in unparsed]
        info = f"{len(valid)} anchors in use"
        if problems:
            info += " · skipped:\n" + "\n".join(problems)
        self.anchor_editor.info.setText(info)
        return valid

    def _refit(self) -> None:
        """Re-run the anchor fit (after switching query or reference, editing the anchors, or
        toggling mirror). With fewer than 3 usable anchors, keeps the previous fit."""
        anchors = self._valid_anchors()
        if len(anchors) < 3:
            self.status.setText(
                f"Need at least 3 anchors present in both point sets (and each point used "
                f"once); have {len(anchors)}. Keeping the previous fit."
            )
            return
        points = self.query.points
        if self.mirror.isChecked():
            points = PointSet(points.names, points.positions * np.array([-1.0, 1.0, 1.0]))
        self.fitted, self.fit_transform = align_with_transform(points, self.reference, anchors)
        self.anchors = anchors

        # Anchor cells (e.g. M4) are already identified, so they aren't matched.
        ref = self.reference
        self.subset_lists = self._resolve_subset()
        self.subset = self.subset_lists if self.subset_editor.is_on() else None
        target_lineages = set(self.target_lineages) if self.subset is None else set(self.subset[0])
        self.targets = ref.filter_to(target_lineages - {r for _, r in anchors})
        self.ref_anchor_layer.data = _zyx(ref.positions[[ref.get_idx(r) for _, r in anchors]])

        ref_subset = ref.filter_to(set(self.subset_lists[0]))
        self.ref_subset_layer.data = _zyx(ref_subset.positions)
        self.ref_subset_layer.features = {"name": [self._cell(n) for n in ref_subset.names]}
        query_subset = self.query.points.filter_to(set(self.subset_lists[1]))
        labels = dict(zip(self.query.points.names, self.query.labels, strict=True))
        # Positions are filled in by `_update`; the count must match now so features attach.
        self.query_subset_layer.data = np.zeros((len(query_subset.names), 3))
        self.query_subset_layer.features = {"name": [labels[n] for n in query_subset.names]}
        self._apply_subset_visibility()
        self._update()

    def _cell(self, lineage: str) -> str:
        """A reference lineage's cell name (spelled like `TARGET_CELLS`), or the lineage."""
        return self.target_lineages.get(lineage) or self.lineage_names.get(lineage, lineage)

    def _resolve_subset(self) -> tuple[list[str], list[str]]:
        """The subset editor's pasted names as (reference lineages, query points) present at
        the current timepoints. Reports misses in the box."""
        ref_tokens, query_tokens = self.subset_editor.applied
        if not ref_tokens and not query_tokens:
            self.subset_editor.info.setText("")
            return [], []
        ref_found, ref_missing = _resolve_names(ref_tokens, self._ref_lookup)
        query_found, query_missing = _resolve_names(query_tokens, self._query_lookup)
        lines = [f"Reference: {len(ref_found)} cells", f"Query: {len(query_found)} points"]
        if ref_missing:
            lines[0] += f" · not found at this timepoint: {', '.join(ref_missing)}"
        if query_missing:
            lines[1] += f" · not found: {', '.join(query_missing)}"
        self.subset_editor.info.setText("\n".join(lines))
        return ref_found, query_found

    def _apply_subset_visibility(self) -> None:
        """Show the subset layers when there's a subset; hide the rest if "show only"."""
        matching, only = self.subset_editor.is_on(), self.subset_editor.show_only.isChecked()
        states = [s for s, on in (("matching", matching), ("showing only", only)) if on]
        self.subset_section.set_title_suffix(f"({', '.join(states)})" if states else "")
        has_subset = any(self.subset_lists)
        for layer in (self.ref_subset_layer, self.query_subset_layer):
            layer.visible = has_subset
        for layer in (
            self.ref_context_layer, self.ref_target_layer, self.ref_intestine_layer,
            self.query_layer,
        ):  # fmt: skip
            layer.visible = not only

    def _reset_adjustments(self) -> None:
        for box in [*self.rotation, *self.translation, self.scale]:
            box.blockSignals(True)
        for box in [*self.rotation, *self.translation]:
            box.setValue(0.0)
        self.scale.setValue(1.0)
        for box in [*self.rotation, *self.translation, self.scale]:
            box.blockSignals(False)
        self._update()

    def _aligned(self) -> PointSet:
        """`self.fitted` with the manual rotation/scale (about its centroid) and shift applied."""
        pos = self.fitted.positions
        center = pos.mean(axis=0)
        rot = Rotation.from_euler("xyz", [b.value() for b in self.rotation], degrees=True)
        shift = np.array([b.value() for b in self.translation])
        moved = self.scale.value() * rot.apply(pos - center) + center + shift
        return PointSet(self.fitted.names, moved)

    def _on_method_changed(self) -> None:
        self.arcade_seeds.setEnabled(self.method_combo.currentText() != _METHOD_NEAREST)
        self._update()

    def _match_neighbor_distance(
        self, aligned: PointSet, candidates: PointSet, transform: Literal["log"] | None
    ) -> list[tuple[str | None, str | None]]:
        """FAQ matching of `candidates` to `self.targets` on pairwise distances, with seeds.

        The seeds are the query's anchors plus, if "Use anterior arcade seeds" is checked, its
        FAQ seeds (any missing from either side at these timepoints are skipped, and with a
        subset, any FAQ seed in it). They're added to both sides and pinned, so they anchor
        the neighborhood structure without being matchable to anything else; their pairs are
        dropped from the result. Only distances *within* each point set are used, so rotation,
        shift and mirroring don't change the result (and with raw distances, neither does
        scale).
        """
        anchor_queries, anchor_refs = {q for q, _ in self.anchors}, {r for _, r in self.anchors}
        extra_seeds = [
            (q, r)
            for q, r in (self.query.faq_seeds if self.arcade_seeds.isChecked() else [])
            if q in aligned.names and r in self.reference.names
            and q not in anchor_queries and r not in anchor_refs
        ]  # fmt: skip
        if self.subset is not None:
            # Cells picked for matching are what's being tested, so they aren't pinned.
            extra_seeds = [
                (q, r)
                for q, r in extra_seeds
                if q not in candidates.names and r not in self.targets.names
            ]
        seeds = [*self.anchors, *extra_seeds]
        seed_queries = {q for q, _ in seeds}
        query = aligned.filter_to(set(candidates.names) | seed_queries)
        ref = self.reference.filter_to(set(self.targets.names) | {r for _, r in seeds})
        matching = match_neighbor_distance(query, ref, seeds=seeds, transform=transform)
        return [(q, r) for q, r in matching if q not in seed_queries]

    def _update(self) -> None:
        aligned = self._aligned()
        ref = self.reference

        self.query_layer.data = _zyx(aligned.positions)
        anchor_pos = np.array([aligned.positions[aligned.get_idx(q)] for q, _ in self.anchors])
        self.query_anchor_layer.data = _zyx(anchor_pos)

        query_subset = aligned.filter_to(set(self.subset_lists[1]))
        self.query_subset_layer.data = _zyx(query_subset.positions)

        # Anchors are already identified, so they aren't matched. Without a subset, the
        # targets are pharyngeal only, so the query's intestine points aren't matched either.
        anchor_names = {q for q, _ in self.anchors}
        if self.subset is None:
            pool = set(aligned.names) - self.query.intestine_names
        else:
            pool = set(self.subset[1])
        candidates = aligned.filter_to(pool - anchor_names)
        method = self.method_combo.currentText()
        if not candidates.names or not self.targets.names:
            matching = []
        elif method == _METHOD_NEAREST:
            matching = match_closest_nodes(candidates, self.targets)
        else:
            transform = "log" if method == _METHOD_FAQ_LOG else None
            matching = self._match_neighbor_distance(aligned, candidates, transform)
        labels = dict(zip(self.query.points.names, self.query.labels, strict=True))
        rows, vectors, colors = [], [], []
        for query, lineage in matching:
            if query is None or lineage is None:
                continue
            target_pos = self.targets.positions[self.targets.get_idx(lineage)]
            query_pos = candidates.positions[candidates.get_idx(query)]
            distance = float(np.linalg.norm(query_pos - target_pos))
            cell = self._cell(lineage)
            query_name = self.query.cell_name(query)
            rows.append(
                {
                    "cell": cell,
                    "lineage": lineage,
                    "query_point": query,
                    "query_label": labels[query],
                    "query_name_agrees": None if query_name is None else query_name == cell,
                    "distance": distance,
                    "distance_over_nn_spacing": distance / self.spacing,
                }
            )
            vectors.append([target_pos[::-1], (query_pos - target_pos)[::-1]])
            colors.append(_match_color(query_name, cell))
        self.matches = pd.DataFrame(rows, columns=_MATCH_COLUMNS)
        self.match_layer.data = np.array(vectors).reshape(-1, 2, 3)
        if colors:
            # The edge_color event redraws with the layer's cached in-view indices, which can
            # still be from the previous (longer) data -- e.g. while the layer is hidden, napari
            # skips its refresh -- and index past the new colors. So set the colors silently and
            # refresh, which recomputes the in-view indices first (or on being shown again).
            with self.match_layer.events.edge_color.blocker():
                self.match_layer.edge_color = colors
            self.match_layer.refresh()

        anchor_ref = np.array([ref.positions[ref.get_idx(r)] for _, r in self.anchors])
        anchor_distances = np.linalg.norm(anchor_pos - anchor_ref, axis=1)
        anchor_rmse = float(np.sqrt(np.mean(anchor_distances**2)))
        self.anchor_rows = pd.DataFrame(
            [
                {
                    "cell": self._cell(r),
                    "lineage": r,
                    "query_point": q,
                    "query_label": labels[q],
                    "query_name_agrees": None,
                    "distance": float(d),
                    "distance_over_nn_spacing": float(d) / self.spacing,
                }
                for (q, r), d in zip(self.anchors, anchor_distances, strict=True)
            ]
        )
        agrees = self.matches["query_name_agrees"]
        self.status.setText(
            f"Query names: {(agrees == True).sum()} agree (green), "  # noqa: E712
            f"{(agrees == False).sum()} disagree (red), "  # noqa: E712
            f"{agrees.isna().sum()} unnamed (yellow)\n"
            f"Median match distance: {self.matches['distance'].median():.1f} px "
            f"({self.matches['distance_over_nn_spacing'].median():.2f} NN spacings)\n"
            f"Anchor RMSE ({len(self.anchors)} anchors): {anchor_rmse:.1f} px · "
            f"NN spacing: {self.spacing:.1f} px\n"
            f"Anchor-fit scale: {self.fit_transform.s:.3f} px/{self.query.units}"
        )

    def _apply_text_offsets(self) -> None:
        layers = [
            self.ref_target_layer, self.query_layer, self.ref_intestine_layer,
            self.ref_subset_layer, self.query_subset_layer,
        ]  # fmt: skip
        for index, layer in enumerate(layers):
            layer.text.translation = self.name_offset_widget.offset(index, ndim=3)

    def _export(self) -> None:
        query = self.query_combo.currentText()
        query_is_wormguides = query != _ALYSSA_SOURCE
        sample_id = self.embryo_combo.currentText()
        query_label = query if query_is_wormguides else "alyssa-dataset-2"
        default = f"pharynx_matches_{query_label}_to_{sample_id}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Export matches", default, "CSV (*.csv)")
        if not path:
            return
        params = {
            "query": query_label,
            "query_time": self.query_time_box.value() if query_is_wormguides else None,
            "embryo": sample_id,
            "time": self.time_box.value(),
            "anchors": ";".join(f"{q}:{r}" for q, r in self.anchors),
            "mirror": self.mirror.isChecked(),
            "matching": self.method_combo.currentText(),
            "arcade_seeds": self.arcade_seeds.isChecked(),
            **{f"rot_{a}_deg": b.value() for a, b in zip("xyz", self.rotation, strict=True)},
            **{f"shift_{a}_px": b.value() for a, b in zip("xyz", self.translation, strict=True)},
            "scale_mult": self.scale.value(),
            "subset_reference": None if self.subset is None else ";".join(self.subset[0]),
            "subset_query": None if self.subset is None else ";".join(self.subset[1]),
        }
        table = pd.concat(
            [self.anchor_rows.assign(anchor=True), self.matches.assign(anchor=False)],
            ignore_index=True,
        )
        table.assign(**params).to_csv(path, index=False)
        self.status.setText(self.status.text() + f"\nExported {path}")

    def name_check_table(self) -> pd.DataFrame:
        """The anchors and current matches as `<query> id, <reference> id, match`.

        `match` is "anchor" for the anchor pairs (listed first), else yes / no / uncertain.

        The id columns are named after the selected datasets, e.g. `alyssa-dataset-2 id` and
        `wg-embryo-1-badger t372 id` (WormGUIDES embryos include their timepoint, so matching
        an embryo to itself at another timepoint still gets distinct column names).
        "uncertain" is a query point with no (or only a tentative) name of its own.
        """
        query = self.query_combo.currentText()
        if query == _ALYSSA_SOURCE:
            query_column = "alyssa-dataset-2 id"
        else:
            query_column = f"{query} t{self.query_time_box.value()} id"
        reference_column = f"{self.embryo_combo.currentText()} t{self.time_box.value()} id"
        agrees = self.matches["query_name_agrees"]
        anchors = pd.DataFrame(
            {
                query_column: self.anchor_rows["query_label"],
                reference_column: self.anchor_rows["cell"],
                "match": "anchor",
            }
        )
        matches = pd.DataFrame(
            {
                query_column: self.matches["query_label"],
                reference_column: self.matches["cell"],
                "match": ["uncertain" if pd.isna(a) else "yes" if a else "no" for a in agrees],
            }
        )
        return pd.concat([anchors, matches], ignore_index=True)

    def _export_name_check(self) -> None:
        query = self.query_combo.currentText()
        query_label = query if query != _ALYSSA_SOURCE else "alyssa-dataset-2"
        default = f"name_check_{query_label}_to_{self.embryo_combo.currentText()}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Export name check", default, "CSV (*.csv)")
        if not path:
            return
        self.name_check_table().to_csv(path, index=False)
        self.status.setText(self.status.text() + f"\nExported {path}")


def main() -> None:
    viewer = napari.Viewer(title="Align pharynx to WormGUIDES", ndisplay=3)
    # Everything is in WormGUIDES coordinates; same orientation as view_wormguides.py, so the
    # embryo isn't shown mirrored.
    viewer.scene.camera.orientation = ("away", "down", "right")
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(AlignPharynxWidget(viewer))
    viewer.window.add_dock_widget(scroll, name="Alignment")
    napari.run()


if __name__ == "__main__":
    main()
