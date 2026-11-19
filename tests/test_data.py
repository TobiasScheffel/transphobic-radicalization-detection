import pandas as pd
import pytest

from hate_detection.data import SCHEMA, load_tides


def write_tides(tmp_path, rows):
    path = tmp_path / "tides.csv"
    pd.DataFrame(rows, columns=["id", "body", "label", "from", "type", "source"]).to_csv(
        path, index=False
    )
    return path


ROWS = [
    (1, "synthetic text one", "Transphobic", "forum_a", "Post", "PlatformA"),
    (2, "synthetic text two", "Not Transphobic", None, "Comment", "PlatformB"),
]


def test_load_tides_maps_schema(tmp_path):
    df = load_tides(write_tides(tmp_path, ROWS))
    assert list(df.columns) == SCHEMA
    assert df["label"].tolist() == [1, 0]
    assert df["platform"].tolist() == ["PlatformA", "PlatformB"]
    assert df["community"].tolist() == ["forum_a", "<missing>"]
    assert df["id"].tolist() == ["1", "2"]


def test_load_tides_rejects_unknown_label(tmp_path):
    rows = [*ROWS, (3, "text", "Maybe", "x", "Post", "PlatformA")]
    with pytest.raises(ValueError, match="labels"):
        load_tides(write_tides(tmp_path, rows))


def test_load_tides_rejects_duplicate_ids(tmp_path):
    rows = [*ROWS, (1, "text", "Transphobic", "x", "Post", "PlatformA")]
    with pytest.raises(ValueError, match="unique"):
        load_tides(write_tides(tmp_path, rows))


def test_load_tides_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"id": [1], "body": ["x"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_tides(path)
