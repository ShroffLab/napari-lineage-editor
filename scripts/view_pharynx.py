"""View images and single-timepoint nucleus annotations from the celegans-pharynx registry.

A minimal sibling of `view_wormguides.py`: no lineages, no Sulston tree, no
editing -- just pick a sample, check image and points representations, and
load them. If any points representation is checked, only that one timepoint
is loaded from each checked image (as a 3D layer), since points are only
annotated at a single timepoint. With no points checked, images load as
lazy full time series.

The "Cell subset" box takes pasted cell names and rings/labels those cells in a "Subset: ..."
layer per points layer; "Show only subset cells" hides the full points layers.

Every layer is scaled by its image's `voxel_size_zyx` (for points: the image
their `depends_on` names, since their coordinates are in that image's
voxels), so layers at different resolutions overlay in physical units.

    uv run scripts/view_pharynx.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import dask
import napari
from pydantic import ValidationError
from qtpy.QtWidgets import QCheckBox, QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget

from napari_lineage_editor.data import load_images, load_points, registry
from napari_lineage_editor.widgets import (
    NAME_TEXT_BLENDING,
    CellSubsetWidget,
    NameOffsetWidget,
    darker,
)

if TYPE_CHECKING:
    from dataset_registry import Registry, Representation

REGISTRY_PATH = Path.home() / "data-registries" / "celegans-pharynx"

# See view_wormguides.py: a few concurrent SMB reads help, too many hurt.
_SMB_READ_THREADS = 4

# In voxels of the points' own image (scaled to physical units with the layer).
_POINTS_SIZE = 4
_POINTS_TEXT_SIZE = 8
# One per points layer, cycled -- as in view_wormguides.py, so the same cell's
# name in different overlaid layers stays distinguishable. Labels are drawn in a darker
# shade (see `darker`), so they stay readable over the (yellow) points.
_NAME_TEXT_COLORS = ["white", "cyan", "magenta", "yellow", "orange"]
_SUBSET_COLOR = "magenta"
_SUBSET_SIZE = _POINTS_SIZE * 1.25

_logger = logging.getLogger(__name__)


def _name_aliases(name: str) -> set[str]:
    """Spellings a pasted name may have in the annotations: as is, and with or without the
    "p" of the MS-derived pharyngeal muscles (annotated as e.g. `m4DL` for `pm4DL`)."""
    return {name, f"p{name}", name.removeprefix("p")}


def _scale(rep: Representation | None) -> tuple[float, float, float] | None:
    """`rep`'s `voxel_size_zyx`, or `None` if `rep` is missing, not an image, or has none."""
    if rep is None or rep.metadata.type != "image":
        return None
    return rep.metadata.voxel_size_zyx


class PharynxLoaderWidget(QWidget):
    def __init__(self, viewer: napari.Viewer, registry: Registry) -> None:
        super().__init__()
        self.viewer = viewer
        self.registry = registry
        self.layers: list[napari.layers.Layer] = []
        self.points_layers: list[napari.layers.Points] = []
        # (index of the points layer it's drawn from, subset layer)
        self.subset_layers: list[tuple[int, napari.layers.Points]] = []

        self._samples_by_name = {
            sample.name: sample
            for sample in sorted(
                (registry.load_sample(sample_id) for sample_id in registry.list_samples()),
                key=lambda sample: sample.name,
            )
        }

        self._combo = QComboBox()
        self._combo.addItems(list(self._samples_by_name))
        self._combo.currentTextChanged.connect(self._on_sample_changed)

        self._rep_checkboxes_layout = QVBoxLayout()
        self._status = QLabel()
        self._status.setWordWrap(True)

        load_button = QPushButton("Load")
        load_button.clicked.connect(self._on_load_clicked)

        self.subset_widget = CellSubsetWidget(aliases=_name_aliases)
        self.subset_widget.changed.connect(self._refresh_subset)
        self.subset_widget.show_only_changed.connect(self._apply_show_only)

        self.name_offset_widget = NameOffsetWidget()
        self.name_offset_widget.changed.connect(self._refresh_name_text_offsets)

        layout = QVBoxLayout()
        layout.addWidget(self._combo)
        layout.addLayout(self._rep_checkboxes_layout)
        layout.addWidget(load_button)
        layout.addWidget(self._status)
        layout.addWidget(self.subset_widget)
        layout.addWidget(self.name_offset_widget)
        layout.addStretch()
        self.setLayout(layout)

        self._on_sample_changed(self._combo.currentText())

    @property
    def _sample_id(self) -> str:
        return self._samples_by_name[self._combo.currentText()].id

    def _load_rep(self, rep_id: str) -> Representation | None:
        """Load a representation, or `None` if its metadata doesn't fit the current schema.

        Older representations in this registry still use the pre-`type`
        metadata format, so skip them rather than failing the whole sample.
        """
        try:
            return self.registry.load_representation(self._sample_id, rep_id)
        except ValidationError:
            _logger.warning("skipping %r: metadata doesn't match the current schema", rep_id)
            return None

    def _on_sample_changed(self, _sample_name: str) -> None:
        while (item := self._rep_checkboxes_layout.takeAt(0)) is not None:
            item.widget().deleteLater()

        skipped = []
        for rep_id in self.registry.list_representations(self._sample_id):
            rep = self._load_rep(rep_id)
            if rep is None or rep.metadata.type not in ("image", "points"):
                skipped.append(rep_id)
                continue
            label = f"{rep.name} ({rep.metadata.type}"
            label += f", t={rep.metadata.time})" if rep.metadata.type == "points" else ")"
            checkbox = QCheckBox(label)
            checkbox.setProperty("representation_id", rep.id)
            self._rep_checkboxes_layout.addWidget(checkbox)
        self._status.setText(f"Not loadable here: {', '.join(skipped)}" if skipped else "")

    def _checked_reps(self) -> list[Representation]:
        reps = []
        for i in range(self._rep_checkboxes_layout.count()):
            checkbox = self._rep_checkboxes_layout.itemAt(i).widget()
            if checkbox.isChecked():
                rep = self._load_rep(checkbox.property("representation_id"))
                if rep is not None:
                    reps.append(rep)
        return reps

    def _clear(self) -> None:
        self._remove_subset_layers()
        for layer in self.layers:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.layers = []
        self.points_layers = []

    def _refresh_name_text_offsets(self) -> None:
        for index, layer in [*enumerate(self.points_layers), *self.subset_layers]:
            layer.text.translation = self.name_offset_widget.offset(index, ndim=layer.ndim)

    def _remove_subset_layers(self) -> None:
        for _, layer in self.subset_layers:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.subset_layers = []

    def _refresh_subset(self) -> None:
        """Redraw a "Subset: ..." layer for each named points layer with any pasted cells."""
        self._remove_subset_layers()
        named = [
            (index, layer)
            for index, layer in enumerate(self.points_layers)
            if "cell_name" in layer.features
        ]
        all_names = {n for _, layer in named for n in layer.features["cell_name"].dropna()}
        found = self.subset_widget.matching(all_names)
        for index, layer in named:
            mask = layer.features["cell_name"].isin(found).to_numpy()
            if not mask.any():
                continue
            subset = napari.layers.Points(
                layer.data[mask],
                name=f"Subset: {layer.name}",
                scale=layer.scale,
                size=_SUBSET_SIZE,
                face_color="transparent",
                border_color=_SUBSET_COLOR,
                border_width=0.15,
                out_of_slice_display=True,
                features=layer.features[mask].reset_index(drop=True),
                text={
                    "string": "{cell_name}",
                    "color": darker(_SUBSET_COLOR),
                    "blending": NAME_TEXT_BLENDING,
                    "size": _POINTS_TEXT_SIZE,
                    "translation": self.name_offset_widget.offset(index, ndim=layer.ndim),
                },
            )
            self.subset_layers.append((index, self.viewer.add_layer(subset)))
        self._apply_show_only()

    def _apply_show_only(self) -> None:
        """Hide the full points layers while "Show only subset cells" is checked."""
        only = self.subset_widget.is_show_only
        for layer in self.points_layers:
            layer.visible = not only

    def _on_load_clicked(self) -> None:
        reps = self._checked_reps()
        image_reps = [rep for rep in reps if rep.metadata.type == "image"]
        points_reps = [rep for rep in reps if rep.metadata.type == "points"]

        times = {rep.metadata.time for rep in points_reps}
        if len(times) > 1:
            raise ValueError(f"checked points are at different timepoints {sorted(times)}")
        time = times.pop() if times else None

        self._clear()
        for rep in image_reps:
            layer = self._image_layer(rep, time)
            if layer is not None:
                self.layers.append(self.viewer.add_layer(layer))
        for index, rep in enumerate(points_reps):
            layer = self.viewer.add_layer(self._points_layer(rep, index))
            self.layers.append(layer)
            self.points_layers.append(layer)
        self._refresh_subset()

        for layer in self.layers:
            if isinstance(layer, napari.layers.Image):
                layer.reset_contrast_limits()
        self.viewer.reset_view()

    def _image_layer(self, rep: Representation, time: int | None) -> napari.layers.Image | None:
        """`rep` as an image layer: just timepoint `time` (3D) if given, else every timepoint (4D).

        Returns `None` (with a warning) if `time` is outside `rep`'s range.
        """
        meta = rep.metadata
        images = load_images(rep, self.registry.path)
        scale = meta.voxel_size_zyx or (1.0, 1.0, 1.0)
        if meta.voxel_size_zyx is None:
            _logger.warning("%r has no voxel_size_zyx; showing it unscaled", rep.name)

        if time is None:
            return napari.layers.Image(
                images,
                name=rep.name,
                blending="additive",
                scale=(1.0, *scale),
                translate=(meta.start_time, 0, 0, 0),
            )
        if not meta.start_time <= time <= meta.end_time:
            _logger.warning(
                "%r has no t=%d (range %d-%d); not loading it",
                rep.name,
                time,
                meta.start_time,
                meta.end_time,
            )
            return None
        return napari.layers.Image(
            images[time - meta.start_time],
            name=f"{rep.name} t={time}",
            blending="additive",
            scale=scale,
        )

    def _points_layer(self, rep: Representation, index: int) -> napari.layers.Points:
        """`rep` as a 3D points layer, scaled by the voxel size of the image it `depends_on`.

        `index` (this layer's position among the loaded points layers) picks
        its name labels' offset direction and color.
        """
        df = load_points(rep, self.registry.path)
        source_id = (rep.depends_on or [None])[0]
        source = self._load_rep(source_id) if source_id is not None else None
        scale = _scale(source)
        if scale is None:
            _logger.warning(
                "%r: no voxel size from its depends_on image %r; showing it unscaled",
                rep.name,
                source_id,
            )
            scale = (1.0, 1.0, 1.0)

        has_names = "cell_name" in df.columns
        return napari.layers.Points(
            df[["z", "y", "x"]].to_numpy(),
            name=f"{rep.name} t={rep.metadata.time}",
            scale=scale,
            size=_POINTS_SIZE,
            face_color="yellow",
            border_color="black",
            out_of_slice_display=True,
            features=df[["cell_name"]] if has_names else None,
            text={
                "string": "{cell_name}",
                "color": darker(_NAME_TEXT_COLORS[index % len(_NAME_TEXT_COLORS)]),
                "blending": NAME_TEXT_BLENDING,
                "size": _POINTS_TEXT_SIZE,
                "translation": self.name_offset_widget.offset(index, ndim=3),
            }
            if has_names
            else None,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    dask.config.set(scheduler="threads", num_workers=_SMB_READ_THREADS)

    reg = registry(REGISTRY_PATH)

    viewer = napari.Viewer(title="Pharynx viewer")
    # Same orientation as view_wormguides.py, so the data isn't shown mirrored.
    viewer.scene.camera.orientation = ("away", "down", "right")
    viewer.window.add_dock_widget(PharynxLoaderWidget(viewer, reg), name="Pharynx data")
    napari.run()


if __name__ == "__main__":
    main()
