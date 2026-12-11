from pathlib import Path

import pandas as pd
import pytest
from dataset_registry import Representation

from napari_lineage_editor.data import CelegansPointsRepMetadata, load_points
from napari_lineage_editor.data._load_points import _load_points

CSV = """name,x_voxels,y_voxels,z_voxels,R,G,B
int9R,365.8,260.3,138.4,255,255,255
int9L,348.9,255.5,105.3,255,255,255
"""


@pytest.fixture
def points_csv(tmp_path: Path) -> Path:
    path = tmp_path / "annotations.csv"
    path.write_text(CSV)
    return path


def test_load_points_with_names(points_csv: Path) -> None:
    df = _load_points(points_csv, time=7)
    expected = pd.DataFrame(
        {
            "time": [7, 7],
            "cell_name": ["int9R", "int9L"],
            "x": [365.8, 348.9],
            "y": [260.3, 255.5],
            "z": [138.4, 105.3],
        }
    )
    pd.testing.assert_frame_equal(df, expected)


def test_load_points_without_names(points_csv: Path) -> None:
    df = _load_points(points_csv, time=3, has_names=False)
    assert list(df.columns) == ["time", "x", "y", "z"]
    assert (df["time"] == 3).all()


def test_load_points_from_representation(points_csv: Path) -> None:
    repres = Representation(
        id="points-test",
        sample_id="sample-test",
        name="points",
        path="registry://annotations.csv",
        metadata=CelegansPointsRepMetadata(time=7),
    )
    df = load_points(repres, registry_root=points_csv.parent)
    assert list(df["cell_name"]) == ["int9R", "int9L"]
    assert (df["time"] == 7).all()
