"""Reading and writing Tabular Learner model files (HDF5).

Format 1 (Tabular Learner <= 0.1.6): dataset ``model`` holds the joblib bytes
of the bare fitted estimator. Training-time preprocessing (imputation,
encoding, normalization, feature selection, ...) is not saved, so a consumer
has to rebuild it and cannot reproduce non-default settings.

Format 2 (Tabular Learner >= 0.1.7) adds:
- dataset ``pipeline``: joblib bytes of PyCaret's fitted preprocessing
  pipeline with the trained model as its last step (what
  ``Experiment.save_model`` writes), so predictions need no new ``setup()``;
- attributes describing the training run (see ``write_model_file``).
Dataset ``model`` is kept in format 2 so older Predictor versions can still
read the file.
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py
import joblib
import numpy as np

FORMAT_VERSION = 2
COLUMN_NAME_RULE = "replace '.' with '_'"


def sanitize_column_names(columns) -> List[str]:
    """Column renaming applied to training (and test) data before setup()."""
    return [str(c).replace(".", "_") for c in columns]


def _dump(obj: Any) -> bytes:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.getvalue()


def pipeline_bytes_from_experiment(exp, model) -> bytes:
    """Serialize preprocessing pipeline + model exactly as PyCaret saves it."""
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp) / "pipeline"
        exp.save_model(model, str(stem), verbose=False)
        return (Path(tmp) / "pipeline.pkl").read_bytes()


def write_model_file(
    path,
    model,
    pipeline_bytes: Optional[bytes],
    *,
    task_type: str,
    target: str,
    feature_columns: List[str],
    pycaret_version: str,
    tool_version: Optional[str] = None,
) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("model", data=np.void(_dump(model)))
        if pipeline_bytes is None:
            f.attrs["format_version"] = 1
            return
        f.create_dataset("pipeline", data=np.void(pipeline_bytes))
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["task_type"] = task_type
        f.attrs["target"] = str(target)
        f.attrs["feature_columns"] = json.dumps([str(c) for c in feature_columns])
        f.attrs["column_name_rule"] = COLUMN_NAME_RULE
        f.attrs["pycaret_version"] = str(pycaret_version)
        if tool_version:
            f.attrs["tabular_learner_version"] = str(tool_version)


class LoadedModel:
    """Contents of a model file: always ``model``; ``pipeline`` in format 2."""

    def __init__(self, model, pipeline=None, attrs: Optional[Dict[str, Any]] = None):
        self.model = model
        self.pipeline = pipeline
        self.attrs = attrs or {}

    @property
    def has_pipeline(self) -> bool:
        return self.pipeline is not None

    @property
    def feature_columns(self) -> Optional[List[str]]:
        raw = self.attrs.get("feature_columns")
        return json.loads(raw) if raw else None

    @property
    def target(self) -> Optional[str]:
        return self.attrs.get("target")


def read_model_file(path) -> LoadedModel:
    with h5py.File(path, "r") as f:
        model = joblib.load(io.BytesIO(bytes(f["model"][()])))
        pipeline = None
        if "pipeline" in f:
            pipeline = joblib.load(io.BytesIO(bytes(f["pipeline"][()])))
        attrs = {
            k: (v.decode() if isinstance(v, bytes) else v)
            for k, v in f.attrs.items()
        }
    return LoadedModel(model, pipeline, attrs)


def select_features(data, feature_columns: List[str]):
    """Rename columns as in training and split into (features, other columns).

    Raises ValueError naming any training features that are missing.
    """
    data = data.copy()
    data.columns = sanitize_column_names(data.columns)
    missing = [c for c in feature_columns if c not in data.columns]
    if missing:
        shown = ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else "")
        raise ValueError(
            f"{len(missing)} feature column(s) used in training are missing "
            f"from the input data ({COLUMN_NAME_RULE} is applied to input "
            f"column names first): {shown}"
        )
    extra = [c for c in data.columns if c not in feature_columns]
    return data[feature_columns], data[extra]
