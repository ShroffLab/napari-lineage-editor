from __future__ import annotations

from psygnal import Signal
from qtpy.QtWidgets import QDoubleSpinBox, QFormLayout, QGroupBox

_DEFAULT_MAGNITUDE = 2.0
_MAX_MAGNITUDE = 50.0


class NameOffsetWidget(QGroupBox):
    """A "Name labels" box with one spinbox: how far each point's name label sits from the point.

    Several points layers (e.g. overlaid lineages) each get a different
    offset *direction* from `offset` rather than a growing magnitude, so the
    same cell's name in different layers doesn't render as indistinguishable
    stacked text, and every label stays the same size/legibility however
    many layers are loaded. Listen to `changed` to reapply `offset` to every
    layer when the spinbox moves.
    """

    changed = Signal()

    def __init__(self, magnitude: float = _DEFAULT_MAGNITUDE) -> None:
        super().__init__("Name labels")
        self._spinbox = QDoubleSpinBox()
        self._spinbox.setRange(0.0, _MAX_MAGNITUDE)
        self._spinbox.setSingleStep(0.5)
        self._spinbox.setValue(magnitude)
        self._spinbox.setToolTip("Distance between each point and its name label")
        self._spinbox.valueChanged.connect(lambda _value: self.changed.emit())

        layout = QFormLayout()
        layout.addRow("Offset from point", self._spinbox)
        self.setLayout(layout)

    @property
    def magnitude(self) -> float:
        return float(self._spinbox.value())

    def offset(self, index: int, ndim: int) -> tuple[float, ...]:
        """The text offset for points layer number `index`, with one entry per data axis.

        Cycles through three directions in the last two (displayed y, x)
        axes -- y only, x only, both -- and leaves every leading axis (t, z)
        at 0. One entry per axis because napari's `TextManager.translation`
        is indexed by the layer's full ndim, not just the two displayed
        axes; a 2-tuple raises IndexError on a 3D/4D layer.

        Args:
            index: Which points layer this is (0, 1, 2, ...).
            ndim: The points layer's number of dimensions, e.g. 3 for
                (z, y, x) or 4 for (t, z, y, x).
        """
        m = self.magnitude
        y, x = [(-m, 0.0), (0.0, -m), (-m, -m)][index % 3]
        return (0.0,) * (ndim - 2) + (y, x)
