"""Hyperparameter search settings for Tabular Learner's tune step.

PyCaret's default search for regularized linear models draws ``alpha`` uniformly
on a linear scale (e.g. 0.01-10 for Elastic Net) and also samples
``fit_intercept=False``. With the default 10 random draws, small penalties are
almost never tried, and ``tune_model`` (``choose_better=True``) then silently
keeps the untuned model. This module lets the caller widen the search:

* ``pycaret``: PyCaret's built-in search space (previous behaviour).
* ``log_regularization``: log-spaced penalty grids, intercept always fitted,
  for the regularized linear models listed in ``LOG_REGULARIZATION_GRIDS``.
  Other models fall back to PyCaret's space.
* ``custom``: a JSON object mapping hyperparameter names to lists of values.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

import numpy as np

LOG = logging.getLogger(__name__)

SEARCH_SPACES = ("pycaret", "log_regularization", "custom")
SEARCH_ALGORITHMS = ("random", "grid")


def _logspace(lo: float, hi: float, n: int) -> list:
    return [float(f"{v:.6g}") for v in np.logspace(lo, hi, n)]


# Keyed by estimator class name, so the same grid serves regression and
# classification estimators of the same family.
LOG_REGULARIZATION_GRIDS: Dict[str, Dict[str, list]] = {
    "ElasticNet": {
        "alpha": _logspace(-4, 1, 41),
        "l1_ratio": [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0],
        "fit_intercept": [True],
    },
    "Lasso": {"alpha": _logspace(-4, 1, 41), "fit_intercept": [True]},
    "Ridge": {"alpha": _logspace(-3, 4, 41), "fit_intercept": [True]},
    "LassoLars": {"alpha": _logspace(-5, 0, 41), "fit_intercept": [True]},
    "RidgeClassifier": {"alpha": _logspace(-3, 4, 41), "fit_intercept": [True]},
    "LogisticRegression": {"C": _logspace(-4, 4, 41)},
}


def estimator_name(model: Any) -> str:
    """Class name of the final estimator, unwrapping PyCaret/sklearn pipelines."""
    est = model
    steps = getattr(est, "steps", None)
    if steps:
        est = steps[-1][1]
    return type(est).__name__


def parse_custom_grid(text: Optional[str]) -> Dict[str, list]:
    """Parse and validate a custom grid given as a JSON object of lists."""
    if text is None or not str(text).strip():
        raise ValueError("Custom search space selected but no grid was given.")
    try:
        grid = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Custom search space is not valid JSON: {exc}") from exc
    if not isinstance(grid, dict) or not grid:
        raise ValueError(
            'Custom search space must be a JSON object, e.g. {"alpha": [0.01, 0.1, 1]}.'
        )
    clean = {}
    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(
                f"Custom search space: '{key}' must map to a non-empty list of values."
            )
        clean[str(key)] = values
    return clean


def validate_grid_keys(grid: Dict[str, list], model: Any) -> None:
    """Fail early, with the valid names, if a grid key is not a model parameter."""
    est = model.steps[-1][1] if getattr(model, "steps", None) else model
    get_params = getattr(est, "get_params", None)
    if get_params is None:
        return
    valid = set(get_params())
    unknown = sorted(k for k in grid if k not in valid)
    if unknown:
        raise ValueError(
            f"Custom search space: {unknown} not hyperparameters of "
            f"{type(est).__name__}. Valid names: {sorted(valid)}"
        )


def grid_size(grid: Dict[str, list]) -> int:
    size = 1
    for values in grid.values():
        size *= len(values)
    return size


def build_tune_kwargs(
    model: Any,
    n_iter: int = 10,
    search_space: str = "pycaret",
    search_algorithm: str = "random",
    custom_grid: Optional[str] = None,
) -> Dict[str, Any]:
    """Keyword arguments for ``exp.tune_model`` plus a description for the report.

    Returns a dict with keys ``kwargs`` (for tune_model) and ``info`` (strings
    describing the search, for logging and the HTML report).
    """
    if search_space not in SEARCH_SPACES:
        raise ValueError(f"Unknown search space '{search_space}'; use one of {SEARCH_SPACES}.")
    if search_algorithm not in SEARCH_ALGORITHMS:
        raise ValueError(
            f"Unknown search algorithm '{search_algorithm}'; use one of {SEARCH_ALGORITHMS}."
        )
    n_iter = int(n_iter)
    if n_iter < 1:
        raise ValueError("Tuning iterations must be at least 1.")

    name = estimator_name(model)
    grid: Optional[Dict[str, list]] = None
    space_used = search_space
    if search_space == "log_regularization":
        grid = LOG_REGULARIZATION_GRIDS.get(name)
        if grid is None:
            LOG.warning(
                "No log-regularization search space for %s; using PyCaret's default.",
                name,
            )
            space_used = "pycaret (no log-regularization space for this model)"
    elif search_space == "custom":
        grid = parse_custom_grid(custom_grid)
        validate_grid_keys(grid, model)

    if search_algorithm == "grid" and grid is None:
        # PyCaret's own grids can hold ~10^6 combinations; an exhaustive search
        # over them is never what the user wants.
        raise ValueError(
            "Grid search needs the log-regularization or a custom search space."
        )

    kwargs: Dict[str, Any] = {"n_iter": n_iter, "search_algorithm": search_algorithm}
    if grid is not None:
        kwargs["custom_grid"] = {k: list(v) for k, v in grid.items()}

    info = {
        "Tuning Search Space": space_used,
        "Tuning Search Algorithm": search_algorithm,
        "Tuning Candidates Tried": (
            str(grid_size(grid)) if search_algorithm == "grid" else str(n_iter)
        ),
    }
    if grid is not None:
        info["Tuning Grid"] = "; ".join(
            f"{k}: {_describe_values(v)}" for k, v in grid.items()
        )
    return {"kwargs": kwargs, "info": info}


def _describe_values(values: list) -> str:
    if len(values) > 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return f"{len(values)} values, {min(values):g} to {max(values):g}"
    return ", ".join(str(v) for v in values)


def tuning_outcome(before: Any, after: Any) -> str:
    """Say whether tune_model kept the tuned model or fell back to the original.

    PyCaret's ``choose_better=True`` returns the untuned model when no candidate
    beats it in cross-validation; without this note the report gives no sign.
    """
    try:
        p0, p1 = before.get_params(), after.get_params()
    except AttributeError:
        return "unknown"
    changed = {k: p1[k] for k in p1 if k in p0 and _differs(p0[k], p1[k])}
    if not changed:
        return (
            "No candidate beat the untuned model in cross-validation, so the "
            "untuned hyperparameters were kept."
        )
    shown = ", ".join(f"{k}={v}" for k, v in sorted(changed.items()))
    return f"Tuned hyperparameters were kept: {shown}."


def _differs(a: Any, b: Any) -> bool:
    try:
        return bool(a != b)
    except Exception:  # array-valued params and the like
        return repr(a) != repr(b)
