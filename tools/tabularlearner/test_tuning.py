import json

import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import Pipeline
from tuning import (
    build_tune_kwargs,
    estimator_name,
    LOG_REGULARIZATION_GRIDS,
    parse_custom_grid,
    tuning_outcome,
)


def test_default_keeps_pycaret_behaviour():
    out = build_tune_kwargs(ElasticNet())
    assert out["kwargs"] == {"n_iter": 10, "search_algorithm": "random"}
    assert out["info"]["Tuning Search Space"] == "pycaret"
    assert out["info"]["Tuning Candidates Tried"] == "10"


def test_log_regularization_elastic_net_grid():
    out = build_tune_kwargs(
        ElasticNet(), n_iter=50, search_space="log_regularization"
    )
    grid = out["kwargs"]["custom_grid"]
    assert grid["fit_intercept"] == [True]
    assert min(grid["alpha"]) == pytest.approx(1e-4)
    assert max(grid["alpha"]) == pytest.approx(10)
    assert 1.0 in grid["l1_ratio"]
    # Log spacing: most of the grid sits below PyCaret's old lower region.
    assert sum(a < 0.2 for a in grid["alpha"]) > len(grid["alpha"]) / 2
    assert out["kwargs"]["n_iter"] == 50


def test_grid_search_reports_full_size():
    out = build_tune_kwargs(
        ElasticNet(), search_space="log_regularization", search_algorithm="grid"
    )
    n = len(LOG_REGULARIZATION_GRIDS["ElasticNet"]["alpha"]) * len(
        LOG_REGULARIZATION_GRIDS["ElasticNet"]["l1_ratio"]
    )
    assert out["info"]["Tuning Candidates Tried"] == str(n)


def test_log_regularization_falls_back_for_other_models():
    out = build_tune_kwargs(RandomForestRegressor(), search_space="log_regularization")
    assert "custom_grid" not in out["kwargs"]
    assert out["info"]["Tuning Search Space"].startswith("pycaret")


def test_grid_search_needs_a_bounded_space():
    with pytest.raises(ValueError, match="Grid search"):
        build_tune_kwargs(ElasticNet(), search_algorithm="grid")


def test_custom_grid_parsed_and_validated():
    text = json.dumps({"alpha": [0.001, 0.01], "l1_ratio": [1.0]})
    out = build_tune_kwargs(Lasso(), search_space="custom", custom_grid=json.dumps({"alpha": [0.1, 1]}))
    assert out["kwargs"]["custom_grid"] == {"alpha": [0.1, 1]}
    assert parse_custom_grid(text) == {"alpha": [0.001, 0.01], "l1_ratio": [1.0]}


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "no grid"),
        ("{alpha: [1]}", "not valid JSON"),
        ("[1, 2]", "JSON object"),
        ('{"alpha": 1}', "non-empty list"),
        ('{"alpha": []}', "non-empty list"),
    ],
)
def test_custom_grid_errors(text, message):
    with pytest.raises(ValueError, match=message):
        parse_custom_grid(text)


def test_custom_grid_unknown_parameter_names_valid_ones():
    with pytest.raises(ValueError, match="l1_ratio"):
        build_tune_kwargs(
            Ridge(), search_space="custom", custom_grid='{"l1_ratio": [0.5]}'
        )


def test_bad_iterations():
    with pytest.raises(ValueError):
        build_tune_kwargs(ElasticNet(), n_iter=0)


def test_estimator_name_unwraps_pipeline():
    assert estimator_name(Pipeline([("m", ElasticNet())])) == "ElasticNet"


def test_tuning_outcome_reports_fallback_and_change():
    base = ElasticNet(alpha=1.0, l1_ratio=0.5)
    assert "untuned hyperparameters were kept" in tuning_outcome(
        base, ElasticNet(alpha=1.0, l1_ratio=0.5)
    )
    msg = tuning_outcome(base, ElasticNet(alpha=0.1, l1_ratio=1.0))
    assert "alpha=0.1" in msg and "l1_ratio=1.0" in msg
