from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from ._utils import to_local_path

if TYPE_CHECKING:
    from pathlib import Path

    from dataset_registry import Representation

# Column names in a points CSV (see `CelegansPointsRepMetadata`), mapped to
# the same names `load_lineage` uses, so points and lineage dataframes can be
# compared or concatenated without renaming.
_POINTS_COLUMNS = {
    "name": "cell_name",
    "x_voxels": "x",
    "y_voxels": "y",
    "z_voxels": "z",
}


def load_points(repres: Representation, registry_root: Path) -> pd.DataFrame:
    """Load a points representation's CSV (see `CelegansPointsRepMetadata`).

    Args:
        repres: A representation with `CelegansPointsRepMetadata` metadata.
        registry_root: The registry's local root, for resolving `registry://` paths.

    Returns:
        See `_load_points`.
    """
    path = to_local_path(repres.path, registry_root=registry_root)
    return _load_points(path, time=repres.metadata.time, has_names=repres.metadata.has_names)


def _load_points(path: Path, time: int, has_names: bool = True) -> pd.DataFrame:
    """Load a single-timepoint points CSV into a dataframe.

    Reads a CSV with columns `x_voxels, y_voxels, z_voxels` and, if
    `has_names`, `name`. Any other columns (e.g. the `R, G, B` display
    colors some annotation tools write) are dropped.

    Args:
        path: Path to the points CSV.
        time: The timepoint the points were annotated at, added as a constant
            `time` column.
        has_names: Whether the CSV has a `name` column to read.

    Returns:
        One row per point, in file order, with columns `time, x, y, z` --
        plus `cell_name` if `has_names` -- matching `load_lineage`'s column
        names. Coordinates are left in voxels of the image the representation
        `depends_on`; multiply by that image's voxel size for physical units.
    """
    columns = {k: v for k, v in _POINTS_COLUMNS.items() if has_names or k != "name"}
    df = pd.read_csv(path, usecols=list(columns)).rename(columns=columns)
    df.insert(0, "time", time)
    return df[["time", *(["cell_name"] if has_names else []), "x", "y", "z"]]
