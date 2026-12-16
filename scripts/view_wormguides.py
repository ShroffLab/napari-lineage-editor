"""View and edit WormGUIDES lineages.

The "Cell subset" box takes pasted cell names (lineages, or cell names such as "M4" via
the lineage table) and rings/labels those cells in a "Subset: ..." layer per loaded lineage;
"Show only subset cells" hides the lineages' full points layers. The subset layers are
redrawn on Apply and on (re)loading lineages, not on every name edit.

    uv run scripts/view_wormguides.py
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import dask
import napari
from celegans_cell_id import load_lineage_to_name
from napari_track_edit.data_views import TracksViewer
from qtpy.QtWidgets import QVBoxLayout, QWidget

from napari_lineage_editor.data import get_sulston, registry
from napari_lineage_editor.widgets import (
    NAME_TEXT_BLENDING,
    CellNavigatorWidget,
    CellSubsetWidget,
    EmbryoLoaderWidget,
    NameOffsetWidget,
    TreeViewControlWidget,
    darker,
)

if TYPE_CHECKING:
    from dataset_registry import Registry
    from funtracks.data_model.tracks import Tracks


REGISTRY_PATH = "janelia://nrs.hhmi.org/shroff/Pharynx_Project/wormguides-data/registry"
IMAGE_METADATA_TYPE = "image"
LINEAGE_METADATA_TYPE = "lineage"

# SMB round-trips dominate read latency here, not CPU decode time, so a
# handful of concurrent reads in flight helps -- but too many threads hammer
# the share and make everything slower, not faster.
_SMB_READ_THREADS = 4

_ACTIVE_POINTS_SIZE = 5
_VIEW_ONLY_POINTS_SIZE = 2

# Lineage points layers are (t, z, y, x).
_POINTS_NDIM = 4

_ACTIVE_NAME_TEXT_COLOR = "white"
_VIEW_ONLY_NAME_TEXT_COLORS = ["cyan", "magenta", "yellow", "orange"]

_SUBSET_COLOR = "magenta"
_SUBSET_SIZE = _ACTIVE_POINTS_SIZE * 1.25
# The lineages' points layers' cell name feature.
_NAME_FEATURE = "Name"


def _lineage_aliases() -> dict[str, set[str]]:
    """`{cell name: lineages}` from the lineage table, under both its spelling and with
    spaces as underscores (e.g. "hyp4" maps to all three hyp4 lineages)."""
    table = load_lineage_to_name()
    aliases: dict[str, set[str]] = defaultdict(set)
    for lineage, name in zip(table["lineage"], table["name"], strict=True):
        aliases[name].add(lineage)
        aliases[name.replace(" ", "_")].add(lineage)
    return dict(aliases)


class ViewWormguides(QWidget):
    def __init__(self, viewer: napari.Viewer, registry: Registry) -> None:
        super().__init__()
        self.viewer = viewer
        viewer.scene.camera.orientation = ("away", "down", "right")
        # widgets
        # archived lineages (superseded by the corrected annotations) aren't offered for loading
        self.data_widget = EmbryoLoaderWidget(registry, show_archived=False)
        self.cell_navigator_widget = CellNavigatorWidget(
            TracksViewer.get_instance(viewer), get_sulston(registry)
        )
        self.tree_view_control_widget = TreeViewControlWidget(viewer)

        # book-keeping of data
        self.image_layers = []
        self.tracks: list[Tracks] = []
        self.tracks_viewers: list[TracksViewer] = []
        self.track_names: list[str] = []

        lineages_by_name = _lineage_aliases()
        self.subset_widget = CellSubsetWidget(
            aliases=lambda name: {name, *lineages_by_name.get(name, ())}
        )
        # (index of the lineage it's drawn from, subset layer); 0 = active, 1+ = view-only
        self.subset_layers: list[tuple[int, napari.layers.Points]] = []

        self.name_offset_widget = NameOffsetWidget()

        # layout
        layout = QVBoxLayout()
        layout.addWidget(self.data_widget)
        layout.addWidget(self.cell_navigator_widget)
        layout.addWidget(self.tree_view_control_widget)
        layout.addWidget(self.subset_widget)
        layout.addWidget(self.name_offset_widget)
        self.setLayout(layout)

        # signals
        self.data_widget.new_data.connect(self.update_data)
        self.name_offset_widget.changed.connect(self._refresh_name_text_offsets)
        self.subset_widget.changed.connect(self._refresh_subset)
        self.subset_widget.show_only_changed.connect(self._apply_show_only)

    def _name_text_offset(self, index: int) -> tuple[float, ...]:
        """Offset for lineage `index` (0 = active, 1+ = view-only overlays)."""
        return self.name_offset_widget.offset(index, ndim=_POINTS_NDIM)

    def _refresh_name_text_offsets(self) -> None:
        for index, tracks_viewer in enumerate(self.tracks_viewers):
            points_layer = tracks_viewer.tracking_layers.points_layer
            if points_layer is not None:
                points_layer.text.translation = self._name_text_offset(index)
        for index, layer in self.subset_layers:
            layer.text.translation = self._name_text_offset(index)

    def _points_layers(self) -> list[tuple[int, napari.layers.Points]]:
        """Each loaded lineage's points layer, with its index (0 = active, 1+ = view-only)."""
        layers = []
        for index, tracks_viewer in enumerate(self.tracks_viewers):
            points_layer = tracks_viewer.tracking_layers.points_layer
            if points_layer is not None:
                layers.append((index, points_layer))
        return layers

    def _remove_subset_layers(self) -> None:
        for _, layer in self.subset_layers:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.subset_layers = []

    def _refresh_subset(self) -> None:
        """Redraw a "Subset: ..." layer, over all timepoints, for each lineage with any of
        the pasted cells.

        A separate layer rather than filtering the lineage's own points, since
        napari-track-edit resets those points' `shown` mask on every selection change.
        """
        self._remove_subset_layers()
        named = [
            (index, layer)
            for index, layer in self._points_layers()
            if _NAME_FEATURE in layer.features
        ]
        all_names = {n for _, layer in named for n in layer.features[_NAME_FEATURE].dropna()}
        found = self.subset_widget.matching(all_names)
        for index, layer in named:
            names = layer.features[_NAME_FEATURE]
            mask = names.isin(found).to_numpy()
            if not mask.any():
                continue
            subset = napari.layers.Points(
                layer.data[mask],
                name=f"Subset: {layer.name}",
                scale=layer.scale,
                translate=layer.translate,
                size=_SUBSET_SIZE,
                face_color="transparent",
                border_color=_SUBSET_COLOR,
                border_width=0.15,
                features={_NAME_FEATURE: names[mask].to_numpy()},
                text={
                    "string": f"{{{_NAME_FEATURE}}}",
                    "color": darker(_SUBSET_COLOR),
                    "blending": NAME_TEXT_BLENDING,
                    "translation": self._name_text_offset(index),
                },
            )
            self.subset_layers.append((index, self.viewer.add_layer(subset)))
        self._apply_show_only()

    def _apply_show_only(self) -> None:
        """Hide the lineages' full points layers while "Show only subset cells" is checked."""
        only = self.subset_widget.is_show_only
        for _, layer in self._points_layers():
            layer.visible = not only

    @property
    def active_tracks(self) -> Tracks | None:
        return self.tracks[0] if len(self.tracks) > 0 else None

    @property
    def active_tracks_name(self) -> str | None:
        return self.track_names[0] if len(self.track_names) > 0 else None

    @property
    def view_only_tracks(self) -> list[Tracks]:
        return self.tracks[1:]

    @property
    def view_only_tracks_names(self) -> list[str]:
        return self.track_names[1:]

    def clear(self):
        self._remove_subset_layers()
        for layer in self.image_layers:
            self.viewer.layers.remove(layer)
        self.image_layers = []
        TracksViewer.get_instance(self.viewer).clear_viewonly_tracks()

    def update_data(
        self,
        images: list[napari.layers.Image],
        tracks_list: list[Tracks],
        tracks_names: list[str],
    ):
        self.clear()
        self.tracks = tracks_list
        self.tracks_viewers = []
        self.track_names = tracks_names
        self.image_layers = images

        for image in images:
            self.viewer.add_layer(image)

        tv = TracksViewer.get_instance(self.viewer)

        if self.active_tracks is not None:
            tv.update_tracks(self.active_tracks, self.active_tracks_name)
            self.tracks_viewers.append(tv)

        if len(self.view_only_tracks) > 0:
            for i, (vot, name) in enumerate(
                zip(self.view_only_tracks, self.view_only_tracks_names, strict=True)
            ):
                tv.add_viewonly_tracks(vot, name)
                overlay_tracks_viewer = tv.viewonly_tracks[name].tracks_viewer
                self.tracks_viewers.append(overlay_tracks_viewer)
                # ViewOnlyTracksGroup colors overlays by tracklet id by default;
                # flatten to one color so multiple overlaid lineages don't
                # compete visually with the editable lineage's own coloring.
                overlay_tracks_viewer.set_color_feature(None)
                self._set_points_size(overlay_tracks_viewer, _VIEW_ONLY_POINTS_SIZE)
                # Active lineage is index 0 (see below), so overlays start at 1.
                self._set_points_text(
                    overlay_tracks_viewer,
                    offset=self._name_text_offset(i + 1),
                    color=_VIEW_ONLY_NAME_TEXT_COLORS[i % len(_VIEW_ONLY_NAME_TEXT_COLORS)],
                )

        self._set_points_text(tv, offset=self._name_text_offset(0), color=_ACTIVE_NAME_TEXT_COLOR)

        self.tree_view_control_widget.set_lineages(
            dict(zip(self.track_names, self.tracks_viewers, strict=True)),
            checked_name=self.active_tracks_name,
        )

        self.configure()
        self._refresh_subset()

    def update_tracks(self, index: int, new_tracks: Tracks):
        self._update_tracks_viewer(index, new_tracks, view_only=index != 0)
        self.tracks[index] = new_tracks
        self._refresh_subset()

    def _update_tracks_viewer(self, index: int, new_tracks: Tracks, *, view_only: bool) -> None:
        """Replace a `TracksViewer`'s tracks, undoing side effects that assume it's the only one.

        `TracksViewer.update_tracks` assumes it's the viewer's one-and-only
        tracks and always:
        - resets `color_feature_key` back to the tracklet id, undoing
          whatever coloring was set before (e.g. the flat, single-color
          coloring `update_data` gives every view-only overlay via
          `set_color_feature(None)`). Always restored, for either kind of
          tracks viewer, so replacing tracks never silently changes how
          they're colored.
        - hides every other Labels/Points layer in the viewer, since it only
          knows to spare its *own* `viewonly_tracks`' layers -- but a
          view-only overlay's own `TracksViewer` instance has no
          `viewonly_tracks` of its own, so it hides the active tracks' and
          every other overlay's points layer too. Always restored, for
          either kind of tracks viewer.
        """
        tracks_viewer = self.tracks_viewers[index]
        color_feature_key = tracks_viewer.color_feature_key
        visible_by_layer = {layer: layer.visible for layer in self.viewer.layers}

        tracks_viewer.update_tracks(new_tracks, self.track_names[index])

        tracks_viewer.set_color_feature(color_feature_key)
        points_size = _VIEW_ONLY_POINTS_SIZE if view_only else _ACTIVE_POINTS_SIZE
        self._set_points_size(tracks_viewer, points_size)
        # `index` is 0 for the active lineage, 1+ for each view-only overlay
        # (see `update_data`), matching `_name_text_offset`'s indexing.
        color = (
            _VIEW_ONLY_NAME_TEXT_COLORS[(index - 1) % len(_VIEW_ONLY_NAME_TEXT_COLORS)]
            if view_only
            else _ACTIVE_NAME_TEXT_COLOR
        )
        self._set_points_text(tracks_viewer, offset=self._name_text_offset(index), color=color)

        for layer, visible in visible_by_layer.items():
            if layer in self.viewer.layers:
                layer.visible = visible

    def _set_points_size(self, tracks_viewer: TracksViewer, size: int) -> None:
        """Set the points layer's default point size the same way its layer-controls slider does.

        `TrackPoints` (napari-track-edit's `Points` subclass) tracks its own
        `default_size`, updated via `set_point_size` -- but only ever called
        from the layer controls' "point size" slider's `current_size` event.
        Setting `.size` directly bypasses `default_size` entirely, so the
        slider never reflects the change and anything that re-derives sizes
        from `default_size` later (e.g. adding a new point) reverts to the
        stale value. Setting `current_size` instead goes through the same
        event `TrackPoints` already listens to, keeping the slider in sync.
        """
        points_layer = tracks_viewer.tracking_layers.points_layer
        if points_layer is not None:
            points_layer.current_size = size

    def _set_points_text(
        self, tracks_viewer: TracksViewer, *, offset: tuple[float, ...], color: str
    ) -> None:
        """Label each point with its cell name, offset/colored so overlaid lineages stay legible.

        `offset`/`color` are per-lineage (see `_name_text_offset`/
        `_VIEW_ONLY_NAME_TEXT_COLORS`), so the same cell's name in different
        overlaid lineages doesn't render as indistinguishable stacked text. The
        label is drawn in a darker shade of `color` (see `darker`), over the points,
        so it stays readable where it overlaps a point.
        """
        points_layer = tracks_viewer.tracking_layers.points_layer
        if points_layer is not None:
            points_layer.text = "Name"
            points_layer.text.translation = offset
            points_layer.text.color = darker(color)
            points_layer.text.blending = NAME_TEXT_BLENDING

    def configure(self):
        tv = TracksViewer.get_instance(self.viewer)
        self._set_points_size(tv, _ACTIVE_POINTS_SIZE)

        for image in self.image_layers:
            image.reset_contrast_limits()

        axis_labels = self.viewer.dims.axis_labels
        if "z" in axis_labels:
            z_axis = axis_labels.index("z")
            margin_left = list(self.viewer.dims.margin_left_step)
            margin_right = list(self.viewer.dims.margin_right_step)
            margin_left[z_axis] = 5
            margin_right[z_axis] = 5
            self.viewer.dims.margin_left_step = tuple(margin_left)
            self.viewer.dims.margin_right_step = tuple(margin_right)


def main() -> None:
    dask.config.set(scheduler="threads", num_workers=_SMB_READ_THREADS)

    reg = registry(REGISTRY_PATH)

    viewer = napari.Viewer(title="Wormguides lineage editor")
    loader_widget = ViewWormguides(viewer, reg)
    viewer.window.add_dock_widget(loader_widget, name="Lineage Editor")

    # DEBUG: pre-configure the shared OrthoViewManager so the plugin menu's
    # "Toggle/Show Orthogonal Views" uses napari-track-edit's TrackGraph-aware
    # copy_layer/sync_filters instead of the unconfigured default.
    from napari_track_edit.data_views.views.ortho_views import initialize_ortho_views

    initialize_ortho_views(viewer)

    napari.run()


if __name__ == "__main__":
    main()
