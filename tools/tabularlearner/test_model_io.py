import io
import tempfile

import h5py
import joblib
import numpy as np
import pandas as pd
import pytest
from model_io import (
    FORMAT_VERSION,
    read_model_file,
    sanitize_column_names,
    select_features,
    write_model_file,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _fitted():
    X = pd.DataFrame({"g_1": [1.0, 2.0, 3.0, 4.0], "g_2": [10.0, 0.0, 5.0, 1.0]})
    y = np.array([1.0, 2.0, 3.0, 5.0])
    pipe = Pipeline([("normalize", StandardScaler()), ("trained_model", Ridge())]).fit(X, y)
    return X, pipe


def test_sanitize_matches_training_rule():
    assert sanitize_column_names(["ENSG1.14", "age", "a.b.c"]) == ["ENSG1_14", "age", "a_b_c"]


def test_format2_round_trip(tmp_path):
    X, pipe = _fitted()
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    path = tmp_path / "m.h5"
    write_model_file(path, pipe.steps[-1][1], buf.getvalue(), task_type="regression",
                     target="AGE", feature_columns=["g_1", "g_2"], pycaret_version="3.3.2")
    loaded = read_model_file(path)
    assert loaded.has_pipeline
    assert loaded.attrs["format_version"] == FORMAT_VERSION
    assert loaded.target == "AGE"
    assert loaded.feature_columns == ["g_1", "g_2"]
    np.testing.assert_allclose(loaded.pipeline.predict(X), pipe.predict(X))
    with h5py.File(path) as f:
        assert set(f) == {"model", "pipeline"}  # "model" kept for older Predictors


def test_format1_when_no_pipeline(tmp_path):
    _, pipe = _fitted()
    path = tmp_path / "m.h5"
    write_model_file(path, pipe.steps[-1][1], None, task_type="regression",
                     target="AGE", feature_columns=["g_1", "g_2"], pycaret_version="3.3.2")
    loaded = read_model_file(path)
    assert not loaded.has_pipeline
    assert loaded.feature_columns is None


def test_reads_legacy_file_written_by_old_tool(tmp_path):
    _, pipe = _fitted()
    path = tmp_path / "old.h5"
    with h5py.File(path, "w") as f, tempfile.NamedTemporaryFile() as tmp:
        joblib.dump(pipe.steps[-1][1], tmp.name)
        f.create_dataset("model", data=np.void(open(tmp.name, "rb").read()))
    loaded = read_model_file(path)
    assert not loaded.has_pipeline and isinstance(loaded.model, Ridge)


def test_select_features_renames_orders_and_passes_through():
    data = pd.DataFrame({"id": ["a", "b"], "g.2": [1, 2], "g.1": [3, 4]})
    feats, others = select_features(data, ["g_1", "g_2"])
    assert list(feats.columns) == ["g_1", "g_2"]
    assert list(others.columns) == ["id"]


def test_select_features_reports_missing():
    with pytest.raises(ValueError, match="1 feature column.*g_2"):
        select_features(pd.DataFrame({"g_1": [1]}), ["g_1", "g_2"])
