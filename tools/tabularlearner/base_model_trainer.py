import base64
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from classification_metrics import (
    labels_in_sample_order,
    weighted_ovr_pr_auc as _weighted_ovr_pr_auc,
)
from explainability_limits import limit_explainability_data
from feature_help_modal import get_feature_metrics_help_modal
from feature_importance import FeatureImportanceAnalyzer
from model_io import pipeline_bytes_from_experiment, write_model_file
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tuning import build_tune_kwargs, tuning_outcome
from utils import (
    add_hr_to_html,
    add_plot_to_html,
    build_tabbed_html,
    encode_image_to_base64,
    get_html_closing,
    get_html_template,
)

logging.basicConfig(level=logging.DEBUG)
LOG = logging.getLogger(__name__)
EXPENSIVE_SHAP_ROW_CAP = 200
RFE_MAX_ROWS = 5000
RFE_MAX_FEATURES = 100
RFE_MAX_ROW_FEATURE_CELLS = 250000


def pr_auc_curve_score(y_true, y_score):
    """
    PR-AUC scorer matching the report's Precision-Recall curve logic.
    """
    return _weighted_ovr_pr_auc(y_true, y_score)


def _add_pr_auc_metric_if_supported(exp):
    """
    Register PyCaret's custom PR-AUC metric only for binary classification.

    PyCaret 3.3.2 can pass multiclass probability matrices through a
    single-column prediction-score path during predict_model(), which raises
    a DataFrame shape error. Multiclass PR-AUC is still computed later by the
    report code from the model's probability matrix.
    """
    if getattr(exp, "is_multiclass", False):
        LOG.info(
            "Skipping PyCaret custom PR-AUC metric for multiclass "
            "classification; report PR-AUC will be computed separately."
        )
        return False
    exp.add_metric(
        id="PR-AUC",
        name="PR-AUC",
        target="pred_proba",
        score_func=pr_auc_curve_score,
    )
    return True


class BaseModelTrainer:
    def __init__(
        self,
        input_file,
        target_col,
        output_dir,
        task_type,
        random_seed,
        test_file=None,
        **kwargs,
    ):
        self.exp = None
        self.input_file = input_file
        self.target_col = target_col
        self.output_dir = output_dir
        self.task_type = task_type
        self.random_seed = random_seed
        self.data = None
        self.target = None
        self.best_model = None
        self.results = None
        self.tuning_results = None
        self.tuning_info = None
        self.features_name = None
        self.plot_feature_names = None
        self.plots = {}
        self.explainer_plots = {}
        self.plots_explainer_html = None
        self.skipped_plot_notes = {}
        self.explainer_scope = None
        self.explainer_dashboard_importance_skipped = False
        self.trees = []
        self.user_kwargs = kwargs.copy()
        for key, value in self.user_kwargs.items():
            setattr(self, key, value)
        if not hasattr(self, "plot_feature_limit"):
            self.plot_feature_limit = 30
        self._shap_row_cap = EXPENSIVE_SHAP_ROW_CAP
        if getattr(self, "polynomial_features", False):
            # Keep feature importance responsive by trimming plots/SHAP rows
            try:
                limit_val = int(self.plot_feature_limit)
            except (TypeError, ValueError):
                limit_val = 30
            self.plot_feature_limit = min(limit_val, 15)
            LOG.info(
                "Polynomial features enabled; limiting feature plots to %s and SHAP rows to %s",
                self.plot_feature_limit,
                self._shap_row_cap,
            )
        self.imputed_training_data = None
        self._best_model_metric_used = None
        self.threshold_metadata = None
        self._threshold_cv_predictions = None
        self.cv_fold_adjustment = None
        self.setup_params = {}
        self.test_file = test_file
        self.test_data = None

        if not self.output_dir:
            raise ValueError(
                "output_dir must be specified and not None"
            )

        # Warn about irrelevant kwargs for the task type
        if self.task_type == "regression" and (
            "probability_threshold" in self.user_kwargs
            or "threshold_mode" in self.user_kwargs
            or "threshold_metric" in self.user_kwargs
        ):
            LOG.warning(
                "Classification threshold settings are ignored for regression tasks."
            )

        LOG.info(f"Model kwargs: {self.__dict__}")

    def load_data(self):
        LOG.info(f"Loading data from {self.input_file}")
        self.data = pd.read_csv(
            self.input_file, sep=None, engine="python"
        )
        self.data.columns = self.data.columns.str.replace(".", "_")

        names = self.data.columns.to_list()
        LOG.info(f"Original dataset columns: {names}")

        target_index = int(self.target_col) - 1
        num_cols = len(names)
        if target_index < 0 or target_index >= num_cols:
            raise ValueError(
                f"Target column number {self.target_col} is invalid. "
                f"Please select a number between 1 and {num_cols}."
            )

        self.target = names[target_index]
        sample_id_column = getattr(self, "sample_id_column", None)
        if sample_id_column:
            if str(sample_id_column).isdigit():
                idx = int(sample_id_column) - 1
                if 0 <= idx < len(names):
                    resolved = names[idx]
                    if sample_id_column in names:
                        LOG.warning(
                            "Sample ID column value '%s' matches a header, but Galaxy data_column "
                            "inputs are interpreted as 1-based indices; using column #%s header '%s'.",
                            sample_id_column,
                            idx + 1,
                            resolved,
                        )
                    LOG.info(
                        "Sample ID column '%s' not found; using column #%s header '%s' instead.",
                        sample_id_column,
                        idx + 1,
                        resolved,
                    )
                    sample_id_column = resolved
                else:
                    raise ValueError(
                        f"Sample ID column index {sample_id_column} is invalid. "
                        f"Please select a number between 1 and {len(names)}."
                    )
            sample_id_column = sample_id_column.replace(".", "_")
            self.sample_id_column = sample_id_column
        else:
            self.sample_id_column = None
        self.sample_id_series = None

        # Conditional drop: only if 'prediction_label' exists and is not
        # the target
        if "prediction_label" in self.data.columns and (
            self.data.columns[target_index] != "prediction_label"
        ):
            LOG.info(
                "Dropping 'prediction_label' column as it's not the target."
            )
            self.data = self.data.drop(columns=["prediction_label"])
        else:
            if self.target == "prediction_label":
                LOG.warning(
                    "Using 'prediction_label' as target column. "
                    "This may not be intended if it's a previous prediction."
                )

        numeric_cols = self.data.select_dtypes(
            include=["number"]
        ).columns
        non_numeric_cols = self.data.select_dtypes(
            exclude=["number"]
        ).columns
        self.data[numeric_cols] = self.data[numeric_cols].apply(
            pd.to_numeric, errors="coerce"
        )
        if len(non_numeric_cols) > 0:
            LOG.info(
                f"Non-numeric columns found: {non_numeric_cols.tolist()}"
            )

        # Update names after possible drop
        names = self.data.columns.to_list()
        LOG.info(f"Dataset columns after processing: {names}")

        sample_id_valid = False
        if sample_id_column:
            if sample_id_column not in self.data.columns:
                LOG.warning(
                    "Sample ID column '%s' not found; proceeding without group-aware split.",
                    sample_id_column,
                )
                sample_id_column = None
                self.sample_id_column = None
            elif sample_id_column == self.target:
                LOG.warning(
                    "Sample ID column '%s' matches target column; skipping group-aware split.",
                    sample_id_column,
                )
                sample_id_column = None
                self.sample_id_column = None
            else:
                sample_id_valid = True

        if self.test_file:
            LOG.info(f"Loading test data from {self.test_file}")
            df_test = pd.read_csv(
                self.test_file, sep=None, engine="python"
            )
            df_test.columns = df_test.columns.str.replace(".", "_")
            self.test_data = df_test

        if sample_id_valid and self.test_data is None:
            train_size = getattr(self, "train_size", None)
            if train_size is None:
                train_size = 0.7
            if train_size <= 0 or train_size >= 1:
                LOG.warning(
                    "Invalid train_size=%s; skipping group-aware split.",
                    train_size,
                )
            else:
                rng = np.random.RandomState(self.random_seed)

                def _allocate_split_counts(n_total: int, probs: list) -> list:
                    if n_total <= 0:
                        return [0 for _ in probs]
                    counts = [0 for _ in probs]
                    active = [i for i, p in enumerate(probs) if p > 0]
                    remainder = n_total
                    if active and n_total >= len(active):
                        for i in active:
                            counts[i] = 1
                        remainder -= len(active)
                    if remainder > 0:
                        probs_arr = np.array(probs, dtype=float)
                        probs_arr = probs_arr / probs_arr.sum()
                        raw = remainder * probs_arr
                        floors = np.floor(raw).astype(int)
                        for i, value in enumerate(floors.tolist()):
                            counts[i] += value
                        leftover = remainder - int(floors.sum())
                        if leftover > 0 and active:
                            frac = raw - floors
                            order = sorted(active, key=lambda i: (-frac[i], i))
                            for i in range(leftover):
                                counts[order[i % len(order)]] += 1
                    return counts

                def _choose_split(counts: list, targets: list, active: list) -> int:
                    remaining = [targets[i] - counts[i] for i in range(len(targets))]
                    best = max(active, key=lambda i: (remaining[i], -counts[i], -targets[i]))
                    if remaining[best] <= 0:
                        best = min(active, key=lambda i: counts[i])
                    return best

                probs = [train_size, 1.0 - train_size]
                targets = _allocate_split_counts(len(self.data), probs)
                counts = [0, 0]
                active = [0, 1]
                train_idx = []
                test_idx = []

                group_series = self.data[sample_id_column].astype(object)
                missing_mask = group_series.isna()
                if missing_mask.any():
                    group_series = group_series.copy()
                    group_series.loc[missing_mask] = [
                        f"__missing__{idx}" for idx in group_series.index[missing_mask]
                    ]
                group_to_indices = {}
                for idx, group_id in group_series.items():
                    group_to_indices.setdefault(group_id, []).append(idx)

                group_ids = sorted(group_to_indices.keys(), key=lambda x: str(x))
                rng.shuffle(group_ids)

                for group_id in group_ids:
                    split_idx = _choose_split(counts, targets, active)
                    counts[split_idx] += len(group_to_indices[group_id])
                    if split_idx == 0:
                        train_idx.extend(group_to_indices[group_id])
                    else:
                        test_idx.extend(group_to_indices[group_id])

                missing_splits = []
                if not train_idx:
                    missing_splits.append("train")
                if not test_idx:
                    missing_splits.append("test")
                if missing_splits:
                    LOG.warning(
                        "Group-aware split using '%s' produced empty %s set; "
                        "falling back to default split.",
                        sample_id_column,
                        " and ".join(missing_splits),
                    )
                else:
                    self.test_data = self.data.loc[test_idx].reset_index(drop=True)
                    self.data = self.data.loc[train_idx].reset_index(drop=True)
                    LOG.info(
                        "Applied group-aware split using '%s' (train=%s, test=%s).",
                        sample_id_column,
                        len(train_idx),
                        len(test_idx),
                    )

        if sample_id_valid:
            self.sample_id_series = self.data[sample_id_column].copy()
            if sample_id_column in self.data.columns:
                self.data = self.data.drop(columns=[sample_id_column])
            if self.test_data is not None and sample_id_column in self.test_data.columns:
                self.test_data = self.test_data.drop(columns=[sample_id_column])

        # Refresh feature lists after any sample-id column removal.
        names = self.data.columns.to_list()
        self.features_name = [n for n in names if n != self.target]
        self.plot_feature_names = self._select_plot_features(self.features_name)

    def _estimate_cv_training_labels(self):
        """
        Estimate the labels that PyCaret will use as the training/CV pool.

        When no separate test file is supplied, PyCaret applies train_size
        during setup. We mirror the relevant split constraints so fold
        validation is based on the pool that will actually be cross-validated.
        """
        if self.data is None or self.target not in self.data.columns:
            return None

        y = pd.Series(self.data[self.target]).reset_index(drop=True)
        if y.empty:
            return y

        if self.test_data is not None:
            return y

        train_size = getattr(self, "train_size", None)
        if train_size is None:
            train_size = 0.7
        try:
            train_size = float(train_size)
        except (TypeError, ValueError):
            return y
        if train_size <= 0 or train_size >= 1:
            return y

        if self.task_type == "classification":
            try:
                from sklearn.model_selection import train_test_split

                _, _, y_train, _ = train_test_split(
                    self.data.drop(columns=[self.target]),
                    y,
                    train_size=train_size,
                    stratify=y,
                    random_state=self.random_seed,
                    shuffle=True,
                )
                return pd.Series(y_train).reset_index(drop=True)
            except Exception as exc:
                LOG.warning(
                    "Could not mirror PyCaret stratified split for CV fold "
                    "validation; using conservative class-count estimate: %s",
                    exc,
                )
                counts = y.value_counts(dropna=False)
                estimated_counts = np.floor(counts * train_size).astype(int)
                values = []
                for label, count in estimated_counts.items():
                    values.extend([label] * int(count))
                return pd.Series(values)

        n_train = int(np.floor(len(y) * train_size))
        n_train = max(0, min(n_train, len(y)))
        return y.iloc[:n_train].reset_index(drop=True)

    def _validate_and_adjust_cross_validation_folds(self):
        """
        Ensure the requested fold count is valid before PyCaret setup.

        If the requested count is too high, lower it to the maximum valid value
        and store the adjustment for the report.
        """
        if getattr(self, "cross_validation", None) is False:
            return

        requested = getattr(self, "cross_validation_folds", None)
        if requested is None:
            requested = 10
        try:
            requested = int(requested)
        except (TypeError, ValueError):
            requested = 10

        y_train = self._estimate_cv_training_labels()
        if y_train is None:
            return
        y_train = pd.Series(y_train).reset_index(drop=True)

        if self.task_type == "classification":
            counts = y_train.value_counts(dropna=False)
            max_valid_folds = int(counts.min()) if not counts.empty else 0
            limiting_reason = (
                "the smallest class in the training/CV pool has "
                f"{max_valid_folds} sample(s)"
            )
        else:
            max_valid_folds = int(len(y_train))
            limiting_reason = (
                "the training/CV pool has "
                f"{max_valid_folds} sample(s)"
            )

        group_series = getattr(self, "sample_id_series", None)
        if group_series is not None:
            n_groups = int(pd.Series(group_series).nunique(dropna=False))
            if n_groups < max_valid_folds:
                max_valid_folds = n_groups
                limiting_reason = (
                    "the training/CV pool has "
                    f"{max_valid_folds} sample group(s)"
                )

        if max_valid_folds < 2:
            raise ValueError(
                "Cross-validation requires at least 2 folds, but "
                f"{limiting_reason}. Disable cross-validation or provide more "
                "training samples."
            )

        if requested < 2:
            adjusted = 2
            reason = "the requested fold count was below the minimum of 2"
        elif requested > max_valid_folds:
            adjusted = max_valid_folds
            reason = limiting_reason
        else:
            self.cross_validation_folds = requested
            return

        LOG.warning(
            "Adjusting cross_validation_folds from %s to %s because %s.",
            requested,
            adjusted,
            reason,
        )
        self.cv_fold_adjustment = {
            "requested": requested,
            "effective": adjusted,
            "reason": reason,
        }
        self.cross_validation_folds = adjusted

    def _select_plot_features(self, all_features):
        limit = getattr(self, "plot_feature_limit", 30)
        if not isinstance(limit, int) or limit <= 0:
            LOG.info(
                "Feature plotting limit disabled (plot_feature_limit=%s).", limit
            )
            return all_features
        if len(all_features) <= limit:
            LOG.info(
                "Feature plotting limit not needed (%s features <= limit %s).",
                len(all_features),
                limit,
            )
            return all_features
        df = self.data[all_features].copy()
        numeric_cols = df.select_dtypes(include=["number"]).columns
        ranked = []
        if len(numeric_cols) > 0:
            variances = (
                df[numeric_cols]
                .var()
                .fillna(0)
                .abs()
                .sort_values(ascending=False)
            )
            ranked = variances.index.tolist()
        selected = []
        for col in ranked:
            if len(selected) >= limit:
                break
            selected.append(col)
        if len(selected) < limit:
            for col in all_features:
                if col in selected:
                    continue
                selected.append(col)
                if len(selected) >= limit:
                    break
        LOG.info(
            "Limiting feature-level plots to %s of %s available features (limit=%s).",
            len(selected),
            len(all_features),
            limit,
        )
        return selected

    def _rfe_data_shape(self):
        X_train = None
        if self.exp is not None:
            for key in ("X_train_transformed", "X_train"):
                try:
                    X_train = self.exp.get_config(key)
                    if X_train is not None:
                        break
                except Exception:
                    continue
        if X_train is not None:
            return int(X_train.shape[0]), int(X_train.shape[1])

        if self.data is not None and self.target in self.data.columns:
            return int(len(self.data)), int(len(self.data.columns) - 1)
        if self.data is not None:
            return int(len(self.data)), int(len(self.data.columns))
        return 0, 0

    def _rfe_skip_reason(self):
        if getattr(self, "polynomial_features", False):
            rows, features = self._rfe_data_shape()
            return (
                "polynomial features are enabled, which expands the transformed "
                "feature space and makes recursive feature elimination too "
                "expensive for the automatic report"
            ), rows, features

        rows, features = self._rfe_data_shape()
        cells = rows * features
        reasons = []
        if rows > RFE_MAX_ROWS:
            reasons.append(f"{rows:,} rows > {RFE_MAX_ROWS:,} row limit")
        if features > RFE_MAX_FEATURES:
            reasons.append(
                f"{features:,} transformed features > "
                f"{RFE_MAX_FEATURES:,} feature limit"
            )
        if cells > RFE_MAX_ROW_FEATURE_CELLS:
            reasons.append(
                f"{cells:,} row-feature cells > "
                f"{RFE_MAX_ROW_FEATURE_CELLS:,} cell limit"
            )
        if not reasons:
            return None, rows, features
        return "; ".join(reasons), rows, features

    def _should_skip_rfe_plot(self):
        force_rfe = bool(getattr(self, "force_rfe_plot", False))
        reason, rows, features = self._rfe_skip_reason()
        if reason is None:
            return False
        if force_rfe:
            LOG.warning(
                "Generating RFE plot despite feasibility warning: %s.",
                reason,
            )
            return False

        cells = rows * features
        note = (
            "Recursive Feature Elimination was skipped because it is "
            "computationally expensive for this dataset "
            f"({rows:,} rows x {features:,} transformed features = "
            f"{cells:,} row-feature cells). Reason: {reason}. "
            "The automatic report only runs RFE when the training data is at "
            f"or below {RFE_MAX_ROWS:,} rows, {RFE_MAX_FEATURES:,} "
            f"transformed features, and {RFE_MAX_ROW_FEATURE_CELLS:,} "
            "row-feature cells. These limits are chosen to avoid RFECV-style "
            "diagnostics running for multiple hours; use model feature "
            "importance and SHAP plots for large datasets."
        )
        self.skipped_plot_notes["rfe"] = note
        LOG.info("Skipping RFE plot: %s", note)
        return True

    def _skipped_plot_note_html(self, name, title):
        note = self.skipped_plot_notes.get(name)
        if not note:
            return ""
        return (
            "<hr>"
            f"{self._summary_plot_title_html(title)}"
            "<div class='report-notice'>"
            f"<strong>{title} skipped:</strong> {note}"
            "</div>"
        )

    def _summary_plot_title_html(self, title):
        return f'<h2 class="validation-plot-title">{title}</h2>'

    def _summary_plot_order(self):
        if self.task_type != "classification":
            return ["learning", "vc", "rfe", "parameter"]

        plots = ["threshold", "learning"]
        is_binary = not getattr(self.exp, "is_multiclass", False)
        if is_binary and "validation_calibration_curve" in self.explainer_plots:
            plots.append("validation_calibration_curve")
        plots.extend([
            "rfe",
            "vc",
            "dimension",
            "manifold",
            "percentage_above_below",
        ])
        return plots

    def setup_pycaret(self):
        LOG.info("Initializing PyCaret")
        self._validate_and_adjust_cross_validation_folds()
        self.setup_params = {
            "target": self.target,
            "session_id": self.random_seed,
            "html": True,
            "log_experiment": False,
            "system_log": False,
            "index": False,
        }
        if self.test_data is not None:
            self.setup_params["test_data"] = self.test_data
        for attr in [
            "train_size",
            "normalize",
            "feature_selection",
            "remove_outliers",
            "remove_multicollinearity",
            "polynomial_features",
            "feature_interaction",
            "feature_ratio",
            "fix_imbalance",
            "n_jobs",
        ]:
            val = getattr(self, attr, None)
            if val is not None:
                self.setup_params[attr] = val
        if getattr(self, "cross_validation_folds", None) is not None:
            self.setup_params["fold"] = self.cross_validation_folds
        LOG.info(self.setup_params)

        group_series = getattr(self, "sample_id_series", None)
        if group_series is not None and getattr(self, "cross_validation", None) is not False:
            n_groups = pd.Series(group_series).nunique(dropna=False)
            fold_count = getattr(self, "cross_validation_folds", None)
            if fold_count is not None and fold_count > n_groups:
                LOG.warning(
                    "cross_validation_folds=%s exceeds unique groups=%s; "
                    "skipping group-aware CV.",
                    fold_count,
                    n_groups,
                )
            else:
                self.setup_params["fold_strategy"] = "groupkfold"
                self.setup_params["fold_groups"] = pd.Series(group_series).reset_index(drop=True)
                LOG.info(
                    "Enabled group-aware CV with %s unique groups.",
                    n_groups,
                )

        if self.task_type == "classification":
            from pycaret.classification import ClassificationExperiment

            self.exp = ClassificationExperiment()
        elif self.task_type == "regression":
            from pycaret.regression import RegressionExperiment

            self.exp = RegressionExperiment()
        else:
            raise ValueError(
                "task_type must be 'classification' or 'regression'"
            )

        self.exp.setup(self.data, **self.setup_params)
        self._capture_imputed_training_data()
        self.setup_params.update(self.user_kwargs)
        if getattr(self, "cross_validation_folds", None) is not None:
            self.setup_params["fold"] = self.cross_validation_folds
            self.setup_params["cross_validation_folds"] = (
                self.cross_validation_folds
            )

    def _build_cv_fold_adjustment_notice(self):
        adjustment = getattr(self, "cv_fold_adjustment", None)
        if not adjustment:
            return ""
        requested = adjustment["requested"]
        effective = adjustment["effective"]
        reason = adjustment["reason"]
        return (
            "<div class='report-notice'>"
            "<strong>Cross-validation folds adjusted:</strong> "
            f"The requested fold count was {requested}, but the tool used "
            f"{effective} because {reason}."
            "</div>"
        )

    def _limit_explainer_data(
        self,
        X,
        y=None,
        context="ExplainerDashboard",
        cap_features=True,
    ):
        """
        Bound expensive ExplainerDashboard SHAP/permutation/PDP inputs.

        Training, model selection, and final metrics keep using the full data;
        this limiter only affects report explainability plots.
        """
        X_limited, y_limited, scope = limit_explainability_data(
            X,
            y,
            model=self.best_model,
            max_features=getattr(self, "plot_feature_limit", 30),
            max_rows=getattr(self, "_shap_row_cap", None),
            random_seed=self.random_seed,
            polynomial_features=getattr(self, "polynomial_features", False),
            cap_features=cap_features,
            context=context,
        )
        self.explainer_scope = scope
        return X_limited, y_limited

    def _explainer_feature_count_exceeds_cap(self):
        scope = getattr(self, "explainer_scope", None)
        return scope is not None and scope.total_features > scope.feature_cap

    def _capture_imputed_training_data(self):
        """
        Cache the dataset as transformed/imputed by PyCaret so downstream
        components (e.g., feature importance) can operate on the exact data
        used for training.
        """
        if self.exp is None:
            return
        try:
            X_processed = self.exp.get_config("X_transformed").copy()
            y_processed = self.exp.get_config("y")
            if isinstance(y_processed, pd.Series):
                y_series = y_processed.reset_index(drop=True)
            else:
                y_series = pd.Series(y_processed)
            y_series.name = self.target
            X_processed = X_processed.reset_index(drop=True)
            self.imputed_training_data = pd.concat(
                [X_processed, y_series], axis=1
            )
            LOG.info(
                "Captured imputed training dataset from PyCaret "
                "(%s rows, %s features).",
                self.imputed_training_data.shape[0],
                self.imputed_training_data.shape[1] - 1,
            )
        except Exception as exc:
            LOG.warning(
                "Unable to capture processed training data from PyCaret: %s",
                exc,
            )
            self.imputed_training_data = None

    def train_model(self):
        LOG.info("Training and selecting the best model")
        if self.task_type == "classification":
            self._pycaret_pr_auc_metric_added = _add_pr_auc_metric_if_supported(
                self.exp
            )
        # Build arguments for compare_models()
        compare_kwargs = {}
        if getattr(self, "models", None):
            compare_kwargs["include"] = self.models

        # Respect explicit cross-validation flag
        if getattr(self, "cross_validation", None) is not None:
            compare_kwargs["cross_validation"] = self.cross_validation

        # Respect explicit fold count
        if getattr(self, "cross_validation_folds", None) is not None:
            compare_kwargs["fold"] = self.cross_validation_folds

        best_metric = getattr(self, "best_model_metric", None)
        if best_metric:
            if (
                self.task_type == "classification"
                and best_metric == "PR-AUC"
                and not getattr(self, "_pycaret_pr_auc_metric_added", False)
            ):
                LOG.warning(
                    "PR-AUC model ranking is not supported for multiclass "
                    "classification in this PyCaret path; ranking models by "
                    "ROC-AUC instead."
                )
                best_metric = "AUC"
            compare_kwargs["sort"] = best_metric
            self._best_model_metric_used = best_metric
            LOG.info(f"Ranking models using metric: {best_metric}")

        LOG.info(f"compare_models kwargs: {compare_kwargs}")
        self.best_model = self.exp.compare_models(**compare_kwargs)
        if isinstance(self.best_model, list):
            if len(self.best_model) == 1:
                self.best_model = self.best_model[0]
            else:
                raise ValueError(
                    "Expected PyCaret compare_models() to return one fitted "
                    f"model, but it returned {len(self.best_model)} models."
                )
        if self.best_model is None or not hasattr(self.best_model, "predict"):
            raise ValueError(
                "PyCaret did not return a fitted model. Check the selected "
                "models, target column, cross-validation folds, and class "
                "balance."
            )
        if self._best_model_metric_used is None:
            self._best_model_metric_used = getattr(self.exp, "_fold_metric", None)
        self.results = self.exp.pull()
        if getattr(self, "tune_model", False):
            tune = build_tune_kwargs(
                self.best_model,
                n_iter=getattr(self, "tuning_n_iter", None) or 10,
                search_space=getattr(self, "tuning_search_space", None) or "pycaret",
                search_algorithm=getattr(self, "tuning_search_algorithm", None) or "random",
                custom_grid=getattr(self, "tuning_custom_grid", None),
            )
            self.tuning_info = dict(tune["info"])
            LOG.info(
                "Tuning hyperparameters of the best model: %s", self.tuning_info
            )
            untuned_model = self.best_model
            self.best_model = self.exp.tune_model(self.best_model, **tune["kwargs"])
            self.tuning_results = self.exp.pull()
            self.tuning_info["Tuning Outcome"] = tuning_outcome(
                untuned_model, self.best_model
            )
            LOG.info(self.tuning_info["Tuning Outcome"])

        if self.task_type == "classification":
            self.results.rename(columns={"AUC": "ROC-AUC"}, inplace=True)
            self.results.rename(
                columns={"PR-AUC-Weighted": "PR-AUC"}, inplace=True
            )
            self._configure_decision_threshold()

        self._collect_test_results_from_pycaret()
        if self.task_type == "classification":
            self.test_result_df.rename(
                columns={"AUC": "ROC-AUC"}, inplace=True
            )
            self.test_result_df.rename(
                columns={"PR-AUC-Weighted": "PR-AUC"}, inplace=True
            )
            self._replace_test_pr_auc()

    def _tuning_info_html(self):
        """Table of how the tune step searched and whether it kept the result."""
        if not self.tuning_info:
            return ""
        info_df = pd.DataFrame(
            list(self.tuning_info.items()), columns=["Setting", "Value"]
        )
        return (
            '<div class="table-wrapper">'
            + info_df.to_html(index=False, escape=True, classes="table")
            + "</div>"
        )

    def _collect_test_results_from_pycaret(self):
        """
        Collect PyCaret's held-out metric table, falling back to local metric
        computation when PyCaret's multiclass predict_model path fails while
        constructing its prediction DataFrame.
        """
        prob_thresh = getattr(self, "probability_threshold", None)
        is_multiclass = (
            self.task_type == "classification"
            and getattr(self.exp, "is_multiclass", False)
        )
        predict_kwargs = {}
        if (
            self.task_type == "classification"
            and prob_thresh is not None
            and not is_multiclass
        ):
            predict_kwargs["probability_threshold"] = prob_thresh

        try:
            _ = self.exp.predict_model(self.best_model, **predict_kwargs)
            self.test_result_df = self.exp.pull()
            return
        except ValueError as exc:
            if not (
                is_multiclass
                and "Shape of passed values" in str(exc)
                and "indices imply" in str(exc)
            ):
                raise
            LOG.warning(
                "PyCaret predict_model failed on multiclass prediction shape; "
                "using GLEAM-computed held-out test metrics instead: %s",
                exc,
            )

        self.test_result_df = self._build_fallback_test_result_df()

    def _build_fallback_test_result_df(self):
        """
        Build a one-row held-out test metric table without PyCaret predict_model.
        This is used only when PyCaret cannot format multiclass predictions.
        """
        preds = self._get_test_predictions_for_report()
        if preds is None:
            LOG.warning(
                "Could not compute fallback held-out test metrics; no test "
                "prediction bundle was available."
            )
            return pd.DataFrame()

        metric_columns = [
            ("Accuracy", "Accuracy"),
            ("ROC-AUC", "ROC-AUC"),
            ("Precision", "Prec."),
            ("Recall", "Recall"),
            ("F1-Score", "F1"),
            ("PR-AUC", "PR-AUC"),
            ("Kappa", "Kappa"),
            ("MCC", "MCC"),
        ]
        row = {}
        for metric_name, column_name in metric_columns:
            value = self._compute_metric_value(metric_name, preds, "Test")
            row[column_name] = value if value is not None else np.nan
        return pd.DataFrame([row])

    def _configure_decision_threshold(self):
        """
        Configure the binary classification decision threshold before final
        held-out scoring, report metrics, plot markers, and model persistence.
        """
        if self.task_type != "classification":
            return

        if getattr(self.exp, "is_multiclass", False):
            self.probability_threshold = None
            self.threshold_metadata = {
                "threshold": None,
                "threshold_source": "Not used (multiclass classification)",
                "threshold_metric": "Not used",
            }
            return

        mode = str(getattr(self, "threshold_mode", "auto") or "auto").lower()
        if mode == "manual":
            threshold = getattr(self, "probability_threshold", None)
            if threshold is None:
                threshold = 0.5
            threshold = float(threshold)
            self._validate_probability_threshold(threshold)
            self.probability_threshold = threshold
            self._threshold_cv_predictions = None
            self.threshold_metadata = {
                "threshold": threshold,
                "threshold_source": "Manual",
                "threshold_metric": "Not used",
            }
            return

        metric = str(getattr(self, "threshold_metric", "F1") or "F1")
        try:
            result = self._optimize_threshold_from_training_cv(metric)
            threshold = float(result["threshold"])
            self._validate_probability_threshold(threshold)
            self.probability_threshold = threshold
            self._threshold_cv_predictions = result.get("predictions")
            self.threshold_metadata = {
                "threshold": threshold,
                "threshold_source": (
                    "Optimized on cross-validated training predictions"
                ),
                "threshold_metric": metric,
                "threshold_score": result["score"],
                "threshold_candidates": result["n_candidates"],
            }
            LOG.info(
                "Optimized binary decision threshold using %s: %.6f "
                "(validation score %.6f)",
                metric,
                threshold,
                result["score"],
            )
        except Exception as exc:
            fallback = 0.5
            self.probability_threshold = fallback
            self._threshold_cv_predictions = None
            self.threshold_metadata = {
                "threshold": fallback,
                "threshold_source": (
                    "Default 0.5 (automatic optimization unavailable)"
                ),
                "threshold_metric": metric,
                "threshold_reason": str(exc),
            }
            LOG.warning(
                "Could not optimize binary decision threshold; "
                "using default threshold %.1f: %s",
                fallback,
                exc,
            )

    def _get_pycaret_config(self, keys):
        for key in keys:
            try:
                val = self.exp.get_config(key)
            except Exception:
                val = getattr(self.exp, key, None)
            if val is not None:
                return val
        return None

    def _optimize_threshold_from_training_cv(self, metric):
        """
        Select a binary classification threshold from out-of-fold training
        probabilities. The external/held-out test set is not used.
        """
        if getattr(self, "cross_validation", None) is False:
            raise ValueError(
                "Automatic threshold optimization requires cross-validation."
            )

        try:
            from sklearn.model_selection import cross_val_predict
        except Exception as exc:
            raise ValueError(f"cross_val_predict unavailable: {exc}") from exc

        X_train = self._get_pycaret_config(["X_train_transformed", "X_train"])
        y_train = self._get_pycaret_config(["y_train_transformed", "y_train"])
        if X_train is None or y_train is None:
            raise ValueError(
                "Training data unavailable for threshold optimization."
            )

        y_series = pd.Series(y_train).reset_index(drop=True)
        if y_series.empty:
            raise ValueError("Training labels are empty.")

        X_df = pd.DataFrame(X_train).reset_index(drop=True)
        if len(X_df) != len(y_series):
            X_df = X_df.iloc[: len(y_series)].reset_index(drop=True)

        cv_gen = self._get_cv_generator(y_series)
        if cv_gen is None:
            raise ValueError("Cross-validation splitter unavailable.")

        cv_groups = getattr(self, "sample_id_series", None)
        if cv_groups is not None:
            cv_groups = pd.Series(cv_groups).reset_index(drop=True)
            if len(cv_groups) != len(y_series):
                LOG.warning(
                    "Skipping group labels for threshold optimization because "
                    "group count (%s) does not match training rows (%s).",
                    len(cv_groups),
                    len(y_series),
                )
                cv_groups = None

        classes = list(getattr(self.best_model, "classes_", []))
        if not classes:
            classes = pd.unique(y_series).tolist()
            try:
                classes = sorted(classes)
            except Exception:
                pass
        if len(classes) != 2:
            raise ValueError(
                "Automatic threshold optimization only supports binary classification."
            )

        try:
            pos_idx = classes.index(1)
        except Exception:
            pos_idx = 1
        pos_idx = min(pos_idx, len(classes) - 1)
        pos_label = classes[pos_idx]
        neg_label = classes[1 - pos_idx]

        cv_predict_kwargs = {
            "cv": cv_gen,
            "method": "predict_proba",
            "n_jobs": getattr(self, "n_jobs", None),
        }
        if cv_groups is not None:
            cv_predict_kwargs["groups"] = cv_groups

        try:
            proba = cross_val_predict(
                self.best_model,
                X_df,
                y_series,
                **cv_predict_kwargs,
            )
        except Exception as exc:
            raise ValueError(
                f"Could not compute cross-validated probabilities: {exc}"
            ) from exc

        scores = np.asarray(proba)
        if scores.ndim != 2 or scores.shape[1] < 2:
            raise ValueError(
                "Cross-validated probabilities are not available for both classes."
            )
        pos_scores = scores[:, min(pos_idx, scores.shape[1] - 1)]

        finite_scores = pos_scores[np.isfinite(pos_scores)]
        if finite_scores.size == 0:
            raise ValueError("Cross-validated probabilities are all non-finite.")
        finite_mask = np.isfinite(pos_scores)
        if not finite_mask.all():
            y_series = y_series[finite_mask].reset_index(drop=True)
            pos_scores = pos_scores[finite_mask]

        thresholds = np.unique(np.concatenate(([0.0, 1.0], finite_scores)))
        metric_key = self._normalize_threshold_metric(metric)
        candidates = []
        for threshold in thresholds:
            y_pred = np.where(pos_scores >= threshold, pos_label, neg_label)
            score = self._score_threshold_metric(
                y_series,
                pd.Series(y_pred),
                metric_key,
                pos_label,
            )
            if score is None or not np.isfinite(score):
                continue
            candidates.append((float(threshold), float(score)))

        if not candidates:
            raise ValueError(
                f"No valid threshold candidates for metric {metric}."
            )

        best_threshold, best_score = max(
            candidates,
            key=lambda item: (
                item[1],
                -abs(item[0] - 0.5),
                -item[0],
            ),
        )
        best_pred = np.where(pos_scores >= best_threshold, pos_label, neg_label)
        return {
            "threshold": best_threshold,
            "score": best_score,
            "n_candidates": len(candidates),
            "predictions": {
                "y_true": y_series,
                "y_pred": pd.Series(best_pred).reset_index(drop=True),
                "y_scores": pos_scores,
                "pos_label": pos_label,
                "neg_label": neg_label,
                "classes": classes,
            },
        }

    @staticmethod
    def _normalize_threshold_metric(metric):
        normalized = str(metric or "F1").strip().lower()
        aliases = {
            "f1": "f1",
            "f1-score": "f1",
            "f1_score": "f1",
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "kappa": "kappa",
            "cohen's kappa": "kappa",
            "cohens kappa": "kappa",
            "mcc": "mcc",
            "matthews correlation coefficient": "mcc",
        }
        if normalized not in aliases:
            raise ValueError(
                "Unsupported threshold metric "
                f"'{metric}'. Use F1, Accuracy, Precision, Recall, Kappa, "
                "or MCC."
            )
        return aliases[normalized]

    @staticmethod
    def _score_threshold_metric(y_true, y_pred, metric_key, pos_label):
        if metric_key == "accuracy":
            return accuracy_score(y_true, y_pred)
        if metric_key == "precision":
            return precision_score(
                y_true,
                y_pred,
                pos_label=pos_label,
                zero_division=0,
            )
        if metric_key == "recall":
            return recall_score(
                y_true,
                y_pred,
                pos_label=pos_label,
                zero_division=0,
            )
        if metric_key == "f1":
            return f1_score(
                y_true,
                y_pred,
                pos_label=pos_label,
                zero_division=0,
            )
        if metric_key == "kappa":
            return cohen_kappa_score(y_true, y_pred)
        if metric_key == "mcc":
            return matthews_corrcoef(y_true, y_pred)
        return None

    @staticmethod
    def _validate_probability_threshold(threshold):
        if threshold < 0.0 or threshold > 1.0:
            raise ValueError(
                "Probability threshold must be between 0.0 and 1.0."
            )

    @staticmethod
    def _format_threshold_value(threshold):
        if threshold is None:
            return None
        try:
            return f"{float(threshold):.3f}"
        except Exception:
            return str(threshold)

    def _threshold_report_rows(self):
        if self.task_type != "classification":
            return []
        if getattr(self.exp, "is_multiclass", False):
            return []

        metadata = self.threshold_metadata or {}
        threshold = metadata.get(
            "threshold", getattr(self, "probability_threshold", None)
        )
        threshold_display = self._format_threshold_value(threshold)
        if threshold_display is None:
            return []

        rows = [
            ["Threshold source", metadata.get("threshold_source", "Unknown")],
            [
                "Threshold optimization metric",
                metadata.get("threshold_metric", "Not used"),
            ],
            ["Decision threshold (Test)", threshold_display],
        ]
        return rows

    def _threshold_plot_note_html(self):
        if self.task_type != "classification":
            return ""
        if getattr(self.exp, "is_multiclass", False):
            return ""

        metadata = self.threshold_metadata or {}
        source = str(metadata.get("threshold_source", "")).lower()
        if "optimized" not in source:
            return ""

        return (
            "<p class='report-footnote'>Note: The threshold marker shown in "
            "the plot can differ slightly from the automatically selected "
            "decision threshold because the plot and the optimizer may use "
            "different threshold grids, rounding, or tie-breaking among "
            "near-equivalent metric values.</p>"
        )

    def save_model(self):
        """Save the model file: bare estimator plus PyCaret's full pipeline.

        The pipeline (training preprocessing + model) lets PyCaret Predictor
        reproduce training-time preprocessing; see model_io.py for the format.
        """
        hdf5_path = Path(self.output_dir) / "pycaret_model.h5"
        try:
            pipeline_bytes = pipeline_bytes_from_experiment(
                self.exp, self.best_model
            )
        except Exception as exc:  # keep producing a usable (format 1) file
            LOG.warning(
                "Could not serialize the PyCaret pipeline (%s); saving the "
                "bare estimator only. Predictions from this file will not "
                "apply training-time preprocessing.",
                exc,
            )
            pipeline_bytes = None
        try:
            import pycaret

            pycaret_version = pycaret.__version__
        except Exception:
            pycaret_version = "unknown"
        write_model_file(
            hdf5_path,
            self.best_model,
            pipeline_bytes,
            task_type=self.task_type,
            target=self.target,
            feature_columns=list(self.features_name or []),
            pycaret_version=pycaret_version,
        )

    def generate_plots(self):
        LOG.info("Generating PyCaret diagnostic pltos")

        # choose the right plots based on task type
        if self.task_type == "classification":
            plot_names = [
                "learning",
                "vc",
                "calibration",
                "dimension",
                "manifold",
                "rfe",
                "threshold",
                "percentage_above_below",
                "pr_auc",
                "roc_auc",
            ]
        else:
            plot_names = ["residuals", "vc", "parameter", "error",
                          "learning"]
        for name in plot_names:
            try:
                ax = self.exp.plot_model(
                    self.best_model, plot=name, save=False
                )
                out_path = Path(self.output_dir) / f"plot_{name}.png"
                if name == "calibration":
                    self._apply_calibration_axis_labels(ax)
                fig = self._get_pycaret_figure(ax)
                fig.savefig(out_path, bbox_inches="tight")
                self.plots[name] = str(out_path)
            except Exception as e:
                LOG.warning(f"Could not generate {name} plot: {e}")

    @staticmethod
    def _apply_calibration_axis_labels(ax):
        """
        Patch PyCaret's calibration matplotlib axis when it omits labels.

        PyCaret builds the reliability curve correctly, but some versions leave
        the x-axis label blank. Mutating the returned axis preserves the plot.
        """
        axes = list(ax.ravel()) if hasattr(ax, "ravel") else [ax]
        for axis in axes:
            if not hasattr(axis, "set_xlabel"):
                continue
            if not axis.get_xlabel():
                axis.set_xlabel("Mean predicted probability")
            if not axis.get_ylabel():
                axis.set_ylabel("Fraction of positives")

    @staticmethod
    def _get_pycaret_figure(ax):
        axes = list(ax.ravel()) if hasattr(ax, "ravel") else [ax]
        for axis in axes:
            if hasattr(axis, "get_figure"):
                return axis.get_figure()
        return ax.get_figure()

    def encode_image_to_base64(self, img_path: str) -> str:
        with open(img_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")

    def _decode_class_labels_for_display(self, values):
        """Map PyCaret-encoded class labels back to the original target values."""
        if self.task_type != "classification" or self.exp is None:
            return values

        try:
            from pycaret.utils.generic import get_label_encoder

            label_encoder = get_label_encoder(self.exp.pipeline)
        except Exception as exc:
            LOG.debug("Could not load label encoder for display labels: %s", exc)
            label_encoder = None

        if label_encoder is None:
            return values

        def _decode_array(arr):
            arr = np.asarray(arr, dtype=object)
            flat = arr.reshape(-1)
            decoded = flat.copy()
            mask = pd.notna(flat)
            if not mask.any():
                return arr

            encoded_vals = flat[mask]
            original_classes = set(getattr(label_encoder, "classes_", []))
            if original_classes:
                try:
                    value_set = set(encoded_vals)
                    encoded_range = set(range(len(original_classes)))
                    if value_set.issubset(original_classes) and not value_set.issubset(encoded_range):
                        return arr
                except Exception:
                    pass
            try:
                decoded_vals = label_encoder.inverse_transform(encoded_vals)
            except Exception:
                try:
                    numeric_vals = pd.to_numeric(encoded_vals, errors="raise")
                    encoded_vals = numeric_vals.astype(int)
                    decoded_vals = label_encoder.inverse_transform(encoded_vals)
                except Exception as exc:
                    LOG.debug(
                        "Could not inverse-transform class labels for display: %s",
                        exc,
                    )
                    return arr

            decoded[mask] = decoded_vals
            return decoded.reshape(arr.shape)

        if isinstance(values, pd.Series):
            decoded = _decode_array(values.to_numpy())
            return pd.Series(decoded, index=values.index, name=values.name)

        decoded = _decode_array(values)
        if isinstance(values, list):
            return decoded.tolist()
        if np.isscalar(values):
            return decoded.reshape(-1)[0]
        return decoded

    def _build_dataset_overview(self):
        """
        Build an HTML table showing label counts for the data used by the
        report. When cross-validation is enabled, validation metrics are based
        on out-of-fold predictions across the training/CV pool, not a single
        fixed validation split.
        """
        if self.task_type != "classification":
            return ""

        def _safe_series(obj):
            try:
                return pd.Series(obj).reset_index(drop=True)
            except Exception:
                return None

        def _get_from_config(keys):
            if self.exp is None:
                return None
            for key in keys:
                try:
                    val = self.exp.get_config(key)
                except Exception:
                    val = getattr(self.exp, key, None)
                if val is not None:
                    return val
            return None

        # Prefer original-label PyCaret splits; fall back to transformed labels
        # only when originals are unavailable.
        y_train = _get_from_config(["y_train", "y_train_transformed"])
        y_test_cfg = _get_from_config(["y_test", "y_test_transformed"])

        if y_train is None and self.data is not None and self.target in self.data.columns:
            y_train = self.data[self.target]

        y_train_series = _safe_series(y_train)

        # Test labels: prefer external/raw labels, then PyCaret original labels,
        # then transformed labels.
        if self.test_data is not None:
            if self.target in self.test_data.columns:
                y_test = self.test_data[self.target]
            elif y_test_cfg is not None:
                y_test = y_test_cfg
            else:
                y_test = None
        else:
            y_test = y_test_cfg

        split_map = {
            "Training": _safe_series(y_train_series),
            "Test": _safe_series(y_test),
        }
        split_map = {
            name: (
                self._decode_class_labels_for_display(series)
                if series is not None
                else None
            )
            for name, series in split_map.items()
        }
        available = {k: v for k, v in split_map.items() if v is not None and not v.empty}
        if not available:
            return ""

        # Collect all labels across available splits (including NaN)
        label_pool = pd.concat(
            available.values(), ignore_index=True
        )
        labels = pd.unique(label_pool)

        def _count_for_label(series, label):
            if series is None or series.empty:
                return None, None
            total = len(series)
            if pd.isna(label):
                cnt = series.isna().sum()
            else:
                cnt = (series == label).sum()
            return int(cnt), total

        rows = []
        for label in labels:
            row = ["NaN" if pd.isna(label) else str(label)]
            for split_name in split_map:
                cnt, total = _count_for_label(split_map.get(split_name), label)
                if cnt is None or total is None:
                    cell = "—"
                else:
                    cell = str(cnt)
                row.append(cell)
            rows.append(row)

        df = pd.DataFrame(rows, columns=["Label", *split_map.keys()])

        return (
            "<h2>Dataset Overview</h2>"
            + '<div class="table-wrapper">'
            + df.to_html(
                index=False,
                classes=["table", "sortable", "table-dataset-overview"],
            )
            + "</div>"
        )

    def _predict_with_thresholds(self, X, y_true):
        """
        Generate predictions/probabilities for a split, respecting an optional
        probability threshold for binary tasks. Returns a dict with y_true,
        y_pred, y_scores (positive-class probs when available), pos_label,
        and neg_label.
        """
        if X is None or y_true is None:
            return None

        y_true_series = pd.Series(y_true).reset_index(drop=True)
        classes = list(getattr(self.best_model, "classes_", []))
        if not classes:
            try:
                classes = pd.unique(y_true_series).tolist()
            except Exception:
                classes = []
        if len(classes) > 1:
            try:
                pos_idx = classes.index(1)
            except Exception:
                pos_idx = 1
        else:
            pos_idx = 0
        pos_idx = min(pos_idx, len(classes) - 1) if classes else 0
        pos_label = (
            classes[pos_idx]
            if len(classes) > pos_idx and pos_idx >= 0
            else (classes[-1] if classes else 1)
        )
        neg_label = None
        if len(classes) >= 2:
            neg_candidates = [c for c in classes if c != pos_label]
            if neg_candidates:
                neg_label = neg_candidates[0]

        prob_thresh = getattr(self, "probability_threshold", None)
        y_scores = None
        try:
            proba = self.best_model.predict_proba(X)
            y_scores = np.asarray(proba) if proba is not None else None
        except Exception:
            y_scores = None

        try:
            if (
                prob_thresh is not None
                and not getattr(self.exp, "is_multiclass", False)
                and y_scores is not None
                and y_scores.ndim == 2
                and y_scores.shape[1] > 1
            ):
                pos_idx = min(pos_idx, y_scores.shape[1] - 1)
                neg_idx = 1 - pos_idx if y_scores.shape[1] > 1 else 0
                if neg_label is None and len(classes) > neg_idx:
                    neg_label = classes[neg_idx]
                y_pred = np.where(
                    y_scores[:, pos_idx] >= prob_thresh,
                    pos_label,
                    neg_label if neg_label is not None else 0,
                )
                y_scores = y_scores[:, pos_idx]
            else:
                y_pred = self.best_model.predict(X)
                if (
                    not getattr(self.exp, "is_multiclass", False)
                    and y_scores is not None
                    and y_scores.ndim == 2
                    and y_scores.shape[1] > 1
                ):
                    pos_idx = min(pos_idx, y_scores.shape[1] - 1)
                    y_scores = y_scores[:, pos_idx]
        except Exception as exc:
            LOG.warning(
                "Falling back to raw predict while computing performance summary: %s",
                exc,
            )
            try:
                y_pred = self.best_model.predict(X)
            except Exception as exc_inner:
                LOG.warning(
                    "Unable to score split after fallback prediction: %s",
                    exc_inner,
                )
                return None
            y_scores = None

        y_pred_series = pd.Series(y_pred).reset_index(drop=True)
        if y_scores is not None:
            y_scores = np.asarray(y_scores)
            if y_scores.ndim > 1 and y_scores.shape[1] == 1:
                y_scores = y_scores.ravel()

        return {
            "y_true": y_true_series,
            "y_pred": y_pred_series,
            "y_scores": y_scores,
            "pos_label": pos_label,
            "neg_label": neg_label,
            "classes": classes,
        }

    def _get_cv_generator(self, y_series):
        """
        Build a cross-validation splitter that mirrors the experiment's
        configuration. Returns None when CV is disabled or not applicable.
        """
        if getattr(self, "cross_validation", None) is False:
            return None

        try:
            cfg_gen = self.exp.get_config("fold_generator")
            if cfg_gen is not None:
                return cfg_gen
        except Exception:
            cfg_gen = None

        folds = (
            getattr(self, "cross_validation_folds", None)
            or self.setup_params.get("fold")
            or getattr(self.exp, "fold", None)
            or 10
        )
        try:
            folds = int(folds)
        except Exception:
            folds = 10

        try:
            y_series = pd.Series(y_series).reset_index(drop=True)
        except Exception:
            y_series = None
        if y_series is None or y_series.empty:
            return None

        if folds < 2:
            return None
        if len(y_series) < folds:
            folds = len(y_series)
        if folds < 2:
            return None

        try:
            from sklearn.model_selection import KFold, StratifiedKFold

            if self.task_type == "classification":
                return StratifiedKFold(
                    n_splits=folds,
                    shuffle=True,
                    random_state=self.random_seed,
                )
            return KFold(
                n_splits=folds,
                shuffle=True,
                random_state=self.random_seed,
            )
        except Exception as exc:
            LOG.warning("Could not build CV generator: %s", exc)
            return None

    def _build_cv_fold_allocation_table(self):
        """
        Build an HTML table showing the train/validation sample allocation for
        each cross-validation fold. This makes the fold sizes visible before
        the PyCaret candidate-model summary.
        """
        if getattr(self, "cross_validation", None) is False:
            return ""

        def _get_from_config(keys):
            for key in keys:
                try:
                    val = self.exp.get_config(key)
                except Exception:
                    val = getattr(self.exp, key, None)
                if val is not None:
                    return val
            return None

        # Prefer the original training/CV pool. Transformed training features
        # can have fewer rows when preprocessing removes samples, for example
        # with remove_outliers=True, which makes them unsuitable for reporting
        # the user-visible CV fold allocation.
        X_train = _get_from_config(["X_train", "X_train_transformed"])
        y_split = _get_from_config(["y_train", "y_train_transformed"])
        y_display = _get_from_config(["y_train", "y_train_transformed"])
        if (
            y_split is None
            and self.data is not None
            and self.target in self.data.columns
        ):
            y_split = self.data[self.target]
            y_display = y_split
        if y_split is None:
            return ""

        y_split_series = pd.Series(y_split).reset_index(drop=True)
        y_display_series = pd.Series(
            y_display if y_display is not None else y_split
        ).reset_index(drop=True)
        if y_split_series.empty:
            return ""

        if len(y_display_series) != len(y_split_series):
            LOG.warning(
                "Using split labels for CV fold allocation display because display "
                "labels could not be aligned."
            )
            y_display_series = y_split_series

        X_df = None
        if X_train is not None:
            try:
                candidate_X = pd.DataFrame(X_train).reset_index(drop=True)
                if len(candidate_X) == len(y_split_series):
                    X_df = candidate_X
            except Exception:
                X_df = None
        if (
            X_df is None
            and self.data is not None
            and self.target in self.data.columns
            and len(self.data) == len(y_split_series)
        ):
            X_df = self.data.drop(columns=[self.target]).reset_index(drop=True)
        if X_df is None:
            LOG.warning(
                "Using row indices for CV fold allocation table because training "
                "features could not be aligned with labels."
            )
            X_df = pd.DataFrame({"_row": range(len(y_split_series))})

        cv_gen = self._get_cv_generator(y_split_series)
        if cv_gen is None:
            return ""

        cv_groups = getattr(self, "sample_id_series", None)
        if cv_groups is not None:
            cv_groups = pd.Series(cv_groups).reset_index(drop=True)
            if len(cv_groups) != len(y_split_series):
                LOG.warning(
                    "Skipping group counts in CV fold allocation table because "
                    "group count (%s) does not match training rows (%s).",
                    len(cv_groups),
                    len(y_split_series),
                )
                cv_groups = None

        try:
            splits = list(cv_gen.split(X_df, y_split_series, groups=cv_groups))
        except TypeError:
            try:
                splits = list(cv_gen.split(X_df, y_split_series))
            except Exception as exc:
                LOG.warning("Could not build CV fold allocation table: %s", exc)
                return ""
        except Exception as exc:
            LOG.warning("Could not build CV fold allocation table: %s", exc)
            return ""

        if not splits:
            return ""

        rows = []
        label_values = []
        if self.task_type == "classification":
            y_display_series = self._decode_class_labels_for_display(y_display_series)
            label_values = labels_in_sample_order(y_display_series)

        def _format_label_counts(indices):
            if self.task_type != "classification":
                return None
            series = pd.Series(y_display_series).iloc[list(indices)].reset_index(drop=True)
            parts = []
            for label in label_values:
                if pd.isna(label):
                    count = int(series.isna().sum())
                    label_text = "NaN"
                else:
                    count = int((series == label).sum())
                    label_text = str(label)
                parts.append(f"{label_text}: {count}")
            return ", ".join(parts)

        for fold_num, (train_idx, validation_idx) in enumerate(splits, start=1):
            row = {
                "Fold": fold_num,
                "Train Samples": len(train_idx),
                "Validation Samples": len(validation_idx),
            }
            if cv_groups is not None:
                row["Train Groups"] = int(pd.Series(cv_groups).iloc[list(train_idx)].nunique(dropna=False))
                row["Validation Groups"] = int(
                    pd.Series(cv_groups).iloc[list(validation_idx)].nunique(dropna=False)
                )
            if self.task_type == "classification":
                row["Train Label Counts"] = _format_label_counts(train_idx)
                row["Validation Label Counts"] = _format_label_counts(validation_idx)
            rows.append(row)

        column_order = ["Fold", "Train Samples"]
        if self.task_type == "classification":
            column_order.append("Train Label Counts")
        column_order.append("Validation Samples")
        if self.task_type == "classification":
            column_order.append("Validation Label Counts")
        if cv_groups is not None:
            column_order.append("Train Groups")
            column_order.append("Validation Groups")

        df = pd.DataFrame(rows)
        df = df[[column for column in column_order if column in df.columns]]
        note = (
            "Note: Sizes can differ by one sample, and group-aware folds can vary more "
            "because rows with the same sample ID stay together."
        )
        return (
            self._build_cv_fold_adjustment_notice()
            + "<h2>Cross-Validation Fold Allocation</h2>"
            + '<div class="table-wrapper">'
            + df.to_html(
                index=False,
                classes=["table", "sortable", "table-cv-fold-allocation"],
            )
            + "</div>"
            + f"<p class='report-footnote'>{note}</p>"
        )

    def _get_cross_validated_predictions(self, X, y):
        """
        Generate cross-validated predictions for the validation split so we
        can report validation metrics for the selected best model.
        """
        if self.task_type != "classification":
            return None
        if getattr(self, "cross_validation", None) is False:
            return None
        cached = getattr(self, "_threshold_cv_predictions", None)
        if cached is not None:
            return cached
        if X is None or y is None:
            return None

        try:
            from sklearn.model_selection import cross_val_predict
        except Exception as exc:
            LOG.warning("cross_val_predict unavailable: %s", exc)
            return None

        y_series = pd.Series(y).reset_index(drop=True)
        if y_series.empty:
            return None

        cv_gen = self._get_cv_generator(y_series)
        if cv_gen is None:
            return None

        X_df = pd.DataFrame(X).reset_index(drop=True)
        if len(X_df) != len(y_series):
            X_df = X_df.iloc[: len(y_series)].reset_index(drop=True)

        cv_groups = getattr(self, "sample_id_series", None)
        if cv_groups is not None:
            cv_groups = pd.Series(cv_groups).reset_index(drop=True)
            if len(cv_groups) != len(y_series):
                LOG.warning(
                    "Skipping group labels for validation metrics because "
                    "group count (%s) does not match training rows (%s).",
                    len(cv_groups),
                    len(y_series),
                )
                cv_groups = None

        classes = list(getattr(self.best_model, "classes_", []))
        if len(classes) > 1:
            try:
                pos_idx = classes.index(1)
            except Exception:
                pos_idx = 1
        else:
            pos_idx = 0
        pos_idx = min(pos_idx, len(classes) - 1) if classes else 0
        pos_label = (
            classes[pos_idx] if len(classes) > pos_idx else 1
        )
        neg_label = None
        if len(classes) >= 2:
            neg_candidates = [c for c in classes if c != pos_label]
            if neg_candidates:
                neg_label = neg_candidates[0]

        prob_thresh = getattr(self, "probability_threshold", None)
        n_jobs = getattr(self, "n_jobs", None)
        cv_predict_kwargs = {"cv": cv_gen, "method": "predict_proba", "n_jobs": n_jobs}
        if cv_groups is not None:
            cv_predict_kwargs["groups"] = cv_groups

        y_scores = None
        try:
            proba = cross_val_predict(
                self.best_model,
                X_df,
                y_series,
                **cv_predict_kwargs,
            )
            y_scores = np.asarray(proba)
        except Exception as exc:
            LOG.debug("Could not compute CV probabilities: %s", exc)

        y_pred = None
        if (
            prob_thresh is not None
            and not getattr(self.exp, "is_multiclass", False)
            and y_scores is not None
            and y_scores.ndim == 2
            and y_scores.shape[1] > 1
        ):
            pos_idx = min(pos_idx, y_scores.shape[1] - 1)
            neg_idx = 1 - pos_idx if y_scores.shape[1] > 1 else 0
            if neg_label is None and len(classes) > neg_idx:
                neg_label = classes[neg_idx]
            y_pred = np.where(
                y_scores[:, pos_idx] >= prob_thresh,
                pos_label,
                neg_label if neg_label is not None else 0,
            )
            y_scores = y_scores[:, pos_idx]
        else:
            try:
                cv_predict_kwargs["method"] = "predict"
                y_pred = cross_val_predict(
                    self.best_model,
                    X_df,
                    y_series,
                    **cv_predict_kwargs,
                )
            except Exception as exc:
                LOG.warning(
                    "Could not compute cross-validated predictions: %s",
                    exc,
                )
                return None
            if (
                not getattr(self.exp, "is_multiclass", False)
                and y_scores is not None
                and y_scores.ndim == 2
                and y_scores.shape[1] > 1
            ):
                pos_idx = min(pos_idx, y_scores.shape[1] - 1)
                y_scores = y_scores[:, pos_idx]

        return {
            "y_true": y_series,
            "y_pred": pd.Series(y_pred).reset_index(drop=True),
            "y_scores": y_scores,
            "pos_label": pos_label,
            "neg_label": neg_label,
            "classes": classes,
        }

    def _get_test_predictions_for_report(self):
        """
        Collect predictions/probabilities for the held-out test split.
        """
        def _get_from_config(keys):
            for key in keys:
                try:
                    val = self.exp.get_config(key)
                except Exception:
                    val = getattr(self.exp, key, None)
                if val is not None:
                    return val
            return None

        X_test = _get_from_config(["X_test_transformed", "X_test"])
        y_test = _get_from_config(["y_test_transformed", "y_test"])
        if (X_test is None or y_test is None) and self.test_data is not None:
            try:
                X_test = self.test_data.drop(columns=[self.target])
                y_test = self.test_data[self.target]
            except Exception as exc:
                LOG.warning(
                    "Could not prepare external test data for performance summary: %s",
                    exc,
                )

        if X_test is None or y_test is None:
            return None

        try:
            return self._predict_with_thresholds(X_test, y_test)
        except Exception as exc:
            LOG.warning(
                "Could not score Test split for performance summary: %s",
                exc,
            )
            return None

    def _get_split_predictions_for_report(self):
        """
        Collect predictions/probabilities for Train/Validation/Test splits so the
        performance table can show consistent metrics across splits.
        """
        if self.task_type != "classification":
            return {}

        def _get_from_config(keys):
            for key in keys:
                try:
                    val = self.exp.get_config(key)
                except Exception:
                    val = getattr(self.exp, key, None)
                if val is not None:
                    return val
            return None

        X_train = _get_from_config(["X_train_transformed", "X_train"])
        y_train = _get_from_config(["y_train_transformed", "y_train"])

        predictions = {}

        # Train metrics (best model on training data)
        if X_train is not None and y_train is not None:
            try:
                train_preds = self._predict_with_thresholds(X_train, y_train)
                if train_preds is not None:
                    predictions["Train"] = train_preds
            except Exception as exc:
                LOG.warning(
                    "Could not score Train split for performance summary: %s",
                    exc,
                )

        # Validation metrics via cross-validation on training data
        try:
            val_preds = self._get_cross_validated_predictions(X_train, y_train)
            if val_preds is not None:
                predictions["Validation"] = val_preds
        except Exception as exc:
            LOG.warning(
                "Could not score Validation split for performance summary: %s",
                exc,
            )

        test_preds = self._get_test_predictions_for_report()
        if test_preds is not None:
            predictions["Test"] = test_preds
        return predictions

    def _compute_metric_value(self, metric_name, preds, split_name):
        """
        Compute a single metric for a given split prediction bundle.
        """
        if preds is None:
            return None

        y_true = preds["y_true"]
        y_pred = preds["y_pred"]
        y_scores = preds.get("y_scores")
        pos_label = preds.get("pos_label")
        neg_label = preds.get("neg_label")
        is_multiclass = getattr(self.exp, "is_multiclass", False)

        def _format_binary_labels(series):
            if pos_label is None:
                return series
            try:
                return (series == pos_label).astype(int)
            except Exception:
                return series

        try:
            if metric_name == "Accuracy":
                return accuracy_score(y_true, y_pred)
            if metric_name == "ROC-AUC":
                if y_scores is None:
                    return None
                if is_multiclass:
                    y_scores_arr = np.asarray(y_scores)
                    if y_scores_arr.ndim != 2:
                        return None
                    classes = preds.get("classes")
                    kwargs = {
                        "multi_class": "ovr",
                        "average": "weighted",
                    }
                    if classes and len(classes) == y_scores_arr.shape[1]:
                        kwargs["labels"] = classes
                    return roc_auc_score(y_true, y_scores_arr, **kwargs)
                y_true_bin = _format_binary_labels(y_true)
                if len(pd.unique(y_true_bin)) < 2:
                    return None
                return roc_auc_score(y_true_bin, y_scores)
            if metric_name == "Precision":
                if is_multiclass:
                    return precision_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    )
                try:
                    return precision_score(
                        y_true, y_pred, pos_label=pos_label, zero_division=0
                    )
                except Exception:
                    return precision_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    )
            if metric_name == "Recall":
                if is_multiclass:
                    return recall_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    )
                try:
                    return recall_score(
                        y_true, y_pred, pos_label=pos_label, zero_division=0
                    )
                except Exception:
                    return recall_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    )
            if metric_name == "F1-Score":
                if is_multiclass:
                    return f1_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    )
                try:
                    return f1_score(
                        y_true, y_pred, pos_label=pos_label, zero_division=0
                    )
                except Exception:
                    return f1_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    )
            if metric_name == "PR-AUC":
                return self._compute_pr_auc_from_predictions(preds)
            if metric_name == "Kappa":
                return cohen_kappa_score(y_true, y_pred)
            if metric_name == "Specificity":
                labels = pd.unique(pd.concat([y_true, y_pred], ignore_index=True))
                if len(labels) != 2:
                    return None
                if pos_label is None or pos_label not in labels:
                    pos_label = labels[1]
                neg_candidates = [lbl for lbl in labels if lbl != pos_label]
                neg_label_final = (
                    neg_label if neg_label in labels else (neg_candidates[0] if neg_candidates else None)
                )
                if neg_label_final is None:
                    return None
                cm = confusion_matrix(
                    y_true, y_pred, labels=[neg_label_final, pos_label]
                )
                if cm.shape != (2, 2):
                    return None
                tn, fp, fn, tp = cm.ravel()
                denom = tn + fp
                return (tn / denom) if denom else None
            if metric_name == "MCC":
                return matthews_corrcoef(y_true, y_pred)
        except Exception as exc:
            LOG.warning(
                "Could not compute %s for %s split: %s",
                metric_name,
                split_name,
                exc,
            )
            return None
        return None

    def _compute_pr_auc_from_predictions(self, preds):
        """
        Compute PR-AUC from the same precision-recall curve definition used
        by the report plot.
        """
        if preds is None:
            return None

        y_scores = preds.get("y_scores")
        if y_scores is None:
            return None

        y_true = preds["y_true"]
        classes = preds.get("classes")
        try:
            pr_auc = _weighted_ovr_pr_auc(
                y_true,
                y_scores,
                labels=classes if classes else None,
            )
            if np.isnan(pr_auc):
                return None
            return pr_auc
        except Exception as exc:
            LOG.warning("Could not compute PR-AUC from curve data: %s", exc)
            return None

    def _replace_test_pr_auc(self):
        """
        Add or replace PyCaret's custom PR-AUC output with the report's
        curve-based PR-AUC for the held-out test split.
        """
        if not isinstance(self.test_result_df, pd.DataFrame):
            return

        preds = self._get_test_predictions_for_report()
        pr_auc = self._compute_pr_auc_from_predictions(preds)
        if pr_auc is None:
            LOG.warning(
                "Could not add or replace PR-AUC; test PR-AUC was unavailable."
            )
            return

        self.test_result_df["PR-AUC"] = pr_auc
        self.test_result_df.drop(
            columns=["PR-AUC-Weighted"], errors="ignore", inplace=True
        )

    def _build_performance_summary_table(self):
        """
        Build a Train/Validation/Test metrics table for classification tasks.
        Returns empty string when metrics are unavailable or not applicable.
        """
        if self.task_type != "classification":
            return ""

        split_predictions = self._get_split_predictions_for_report()
        if not split_predictions:
            return ""

        metric_names = [
            "Accuracy",
            "ROC-AUC",
            "Precision",
            "Recall",
            "F1-Score",
            "PR-AUC",
            "Specificity",
            "MCC",
        ]

        def _fmt(value):
            if value is None:
                return "—"
            try:
                if isinstance(value, (float, np.floating)) and (
                    np.isnan(value) or np.isinf(value)
                ):
                    return "—"
                return f"{value:.3f}"
            except Exception:
                return str(value)

        validation_enabled = getattr(self, "cross_validation", None) is not False
        columns = ["Metric", "Train"]
        if validation_enabled:
            columns.append("Validation")
        columns.append("Test")

        rows = []
        validation_preds = split_predictions.get("Validation")
        for metric in metric_names:
            row = [metric]
            # Train
            train_val = self._compute_metric_value(
                metric, split_predictions.get("Train"), "Train"
            )
            row.append(_fmt(train_val))

            # Validation belongs only to final evaluation when user-facing
            # cross-validation is enabled. PyCaret model-selection metrics are
            # reported separately in the Model Comparison tab.
            if validation_enabled:
                val_val = self._compute_metric_value(
                    metric, validation_preds, "Validation"
                )
                row.append(_fmt(val_val))

            # Test
            test_val = self._compute_metric_value(
                metric, split_predictions.get("Test"), "Test"
            )
            row.append(_fmt(test_val))
            rows.append(row)

        df = pd.DataFrame(rows, columns=columns)
        return (
            "<h2>Best Model Performance</h2>"
            + '<div class="table-wrapper">'
            + df.to_html(
                index=False,
                classes=["table", "sortable", "table-perf-summary"],
            )
            + "</div>"
        )

    @staticmethod
    def _prepare_model_comparison_display_df(df, metric_prefix=""):
        """
        Prepare PyCaret comparison output for the HTML report.

        This table must remain a direct PyCaret model-comparison table. Do not
        inject selected-model metrics here; those belong in Best Model
        Performance, where all split metrics are computed from the same
        prediction bundles.
        """
        display_df = df.copy()
        display_df.drop(
            columns=[
                "TT (Ec)",
                "TT (Sec)",
                "PR-AUC",
                "PR-AUC-Weighted",
                "PRC",
            ],
            errors="ignore",
            inplace=True,
        )
        if metric_prefix:
            metric_columns = {
                "Accuracy",
                "ROC-AUC",
                "AUC",
                "Precision",
                "Prec.",
                "Prec",
                "Recall",
                "F1-Score",
                "F1",
                "Kappa",
                "MCC",
                "Log Loss",
                "LogLoss",
                "MAE",
                "MSE",
                "RMSE",
                "R2",
                "RMSLE",
                "MAPE",
            }
            display_df.rename(
                columns={
                    col: f"{metric_prefix}{col}"
                    for col in display_df.columns
                    if col in metric_columns
                },
                inplace=True,
            )
        return display_df

    def _resolve_plot_callable(self, key, fig_or_fn, section):
        """
        Safely execute stored plot callables so a single failure does not
        abort the entire HTML report generation.
        """
        if fig_or_fn is None:
            return None
        try:
            return fig_or_fn() if callable(fig_or_fn) else fig_or_fn
        except Exception as exc:
            extra = ""
            if isinstance(exc, ValueError) and "Input contains NaN" in str(exc):
                extra = (
                    " (model returned NaN probabilities; "
                    "consider checking data preprocessing)"
                )
            LOG.warning(
                "Skipping %s plot '%s' due to error: %s%s",
                section,
                key,
                exc,
                extra,
            )
            return None

    @staticmethod
    def _format_parameter_label(parameter):
        """
        Convert model parameter keys like 'fit_intercept' to readable report
        labels like 'Fit Intercept'.
        """
        parts = str(parameter).replace("__", " ").replace("_", " ").split()
        return " ".join(part if part.isupper() else part.capitalize()
                        for part in parts)

    @staticmethod
    def _runtime_resource_rows(all_params, fallback_n_jobs=None):
        """Describe the CPU parallelism used by the PyCaret experiment."""
        n_jobs = all_params.get("n_jobs", fallback_n_jobs)
        try:
            normalized_n_jobs = int(n_jobs)
        except (TypeError, ValueError):
            normalized_n_jobs = n_jobs

        if normalized_n_jobs == -1:
            worker_count = "All available CPUs (-1)"
        elif normalized_n_jobs is None:
            worker_count = "Not recorded"
        else:
            worker_count = normalized_n_jobs

        return [
            ["Compute Resource", "CPU"],
            ["Parallel Worker Count", worker_count],
        ]

    def save_html_report(self):
        LOG.info("Saving HTML report")

        # 1) Determine best model name
        try:
            best_model_name = str(self.results.iloc[0]["Model"])
        except Exception:
            best_model_name = type(self.best_model).__name__
        LOG.info(f"Best model determined as: {best_model_name}")

        # 2) Compute training sample count
        try:
            n_train = self.exp.X_train.shape[0]
        except Exception:
            n_train = getattr(
                self.exp, "X_train_transformed", pd.DataFrame()
            ).shape[0]

        # 3) Build setup parameters table
        all_params = self.setup_params.copy()
        if self.task_type == "classification" and (
            hasattr(self, "probability_threshold")
        ):
            all_params["probability_threshold"] = (
                self.probability_threshold
            )
        metric_label = self._best_model_metric_used or getattr(
            self.exp, "_fold_metric", None
        )
        setup_rows = []
        if metric_label:
            setup_rows.append(["Best Model Metric", metric_label])

        display_keys = [
            "Target",
            "Random Seed",
            "Train Size",
            "Normalize",
            "Feature Selection",
            "Cross Validation",
            "Cross Validation Folds",
            "Remove Outliers",
            "Remove Multicollinearity",
            "Polynomial Features",
            "Models",
        ]
        if self.task_type == "classification":
            display_keys.extend([
                "Fix Imbalance",
            ])
        for key in display_keys:
            pk = key.lower().replace(" ", "_")
            if key == "Random Seed":
                pk = "session_id"
            v = all_params.get(pk)
            if key == "Train Size":
                dv = f"{n_train} rows"
            elif key in {
                "Normalize",
                "Feature Selection",
                "Remove Outliers",
                "Remove Multicollinearity",
                "Polynomial Features",
                "Fix Imbalance",
            }:
                dv = bool(v)
            elif key == "Cross Validation":
                dv = True if v is None else bool(v)
            elif key == "Cross Validation Folds":
                cv_enabled = all_params.get("cross_validation")
                if cv_enabled is False:
                    dv = "None"
                else:
                    dv = v if v is not None else 10
                    adjustment = getattr(self, "cv_fold_adjustment", None)
                    if adjustment:
                        dv = (
                            f"{adjustment['effective']} "
                            f"(adjusted from {adjustment['requested']})"
                        )
            elif key == "Models":
                dv = ", ".join(map(str, v)) if isinstance(
                    v, (list, tuple)
                ) else "None"
            else:
                dv = v if v is not None else "None"
            setup_rows.append([key, dv])
        setup_rows.extend(self._threshold_report_rows())
        adjustment = getattr(self, "cv_fold_adjustment", None)
        if adjustment:
            setup_rows.append([
                "Cross Validation Fold Adjustment Reason",
                adjustment["reason"],
            ])
        setup_rows.extend(
            self._runtime_resource_rows(
                all_params,
                fallback_n_jobs=getattr(self, "n_jobs", None),
            )
        )

        df_setup = pd.DataFrame(setup_rows, columns=["Parameter", "Value"])
        df_setup.to_csv(
            Path(self.output_dir) / "setup_params.csv", index=False
        )

        # 4) Persist CSVs
        self.results.to_csv(
            Path(self.output_dir) / "comparison_results.csv",
            index=False
        )
        self.test_result_df.to_csv(
            Path(self.output_dir) / "test_results.csv", index=False
        )
        best_model_params_df = pd.DataFrame(
            self.best_model.get_params().items(),
            columns=["Parameter", "Value"]
        )
        best_model_params_df.to_csv(
            Path(self.output_dir) / "best_model.csv", index=False
        )
        best_model_params_display_df = best_model_params_df.copy()
        best_model_params_display_df["Parameter"] = (
            best_model_params_display_df["Parameter"].map(
                self._format_parameter_label
            )
        )

        if self.tuning_results is not None:
            self.tuning_results.to_csv(
                Path(self.output_dir) / "tuning_results.csv",
                index=False
            )

        # 5) Header
        header = f"<h2>Best Model: {best_model_name}</h2>"

        validation_enabled = getattr(self, "cross_validation", None) is not False

        # — Model Comparison & Configuration —
        val_df = self._prepare_model_comparison_display_df(
            self.results,
        )
        dataset_overview_html = self._build_dataset_overview()
        performance_summary_html = self._build_performance_summary_table()
        cv_fold_allocation_html = self._build_cv_fold_allocation_table()
        # mapping raw plot keys to user-friendly titles
        plot_title_map = {
            "learning": "Learning Curve",
            "vc": "Validation Curve",
            "calibration": "Calibration Curve",
            "dimension": "Dimensionality Reduction",
            "manifold": "t-SNE",
            "rfe": "Recursive Feature Elimination",
            "threshold": "Threshold Plot",
            "percentage_above_below": "Percentage Above vs. Below Cutoff",
            "class_report": "Per-Class Metrics",
            "pr_auc": "Precision-Recall Curve",
            "roc_auc": "Receiver Operating Characteristic AUC",
            "calibration_curve": "Calibration Curve",
            "validation_calibration_curve": "Calibration Curve",
            "test_calibration_curve": "Calibration Curve",
            "predicted_vs_actual": "Predicted vs Actual",
            "residuals": "Residuals Distribution",
            "error": "Prediction Error Distribution",
        }
        summary_tab_label = "Validation Summary"
        summary_heading = (
            "Internal Cross-Validation Summary Across Candidate Models"
            if validation_enabled
            else "Internal Holdout Summary Across Candidate Models"
        )
        if self.task_type == "classification":
            model_selection_note = (
                "Note: This table reports PyCaret's internal cross-validation "
                "metrics used to rank candidate models. These values can "
                "slightly differ from Best Model Performance table."
                if validation_enabled
                else "Note: Cross-validation was disabled. The candidate-model "
                "table reports PyCaret's internal holdout metrics used to rank "
                "candidate models. "
                "No final Validation column is shown."
            )
            tuning_note = (
                "Note: The tuning table reports PyCaret's tuning output for the "
                "selected model. It is separate from the final Train, Validation, "
                "and Test metrics in Best Model Performance."
                if validation_enabled
                else "Note: The tuning table reports PyCaret's tuning output for "
                "the selected model. It is separate from the final Train and Test "
                "metrics in Best Model Performance."
            )
        else:
            model_selection_note = (
                "Note: The candidate-model table reports PyCaret's internal "
                "cross-validation metrics used to rank candidate models. Final "
                "selected-model holdout metrics are reported separately in Test "
                "Summary."
                if validation_enabled
                else "Note: Cross-validation was disabled. The candidate-model "
                "table reports PyCaret's internal holdout metrics used to rank "
                "candidate models. Final selected-model holdout metrics are "
                "reported separately in Test Summary."
            )
            tuning_note = (
                "Note: The tuning table reports PyCaret's tuning output for the "
                "selected model. It is separate from the final selected-model "
                "holdout metrics in Test Summary."
            )
        summary_html = (
            cv_fold_allocation_html
            + f"<h2>{summary_heading}</h2>"
            + '<div class="table-wrapper">'
            + val_df.to_html(
                index=False,
                classes=["table", "sortable", "table-model-comparison"],
            )
            + "</div>"
            + f"<p class='report-footnote'>{model_selection_note}</p>"
        )

        if self.tuning_results is not None:
            tuning_df = self._prepare_model_comparison_display_df(
                self.tuning_results,
            )
            summary_html += (
                f"<h2>{best_model_name}: Tuning Summary</h2>"
                + self._tuning_info_html()
                + '<div class="table-wrapper">'
                + tuning_df.to_html(index=False, classes="table sortable")
                + "</div>"
                + f"<p class='report-footnote'>{tuning_note}</p>"
            )

        config_html = (
            header
            + dataset_overview_html
            + performance_summary_html
            + "<h2>Experiment and Data Parameters</h2>"
            + '<div class="table-wrapper">'
            + df_setup.to_html(
                index=False,
                classes=["table", "sortable", "table-setup-params"],
            )
            + "</div>"
            # — Hyperparameters
            + "<h2>Best Model Hyperparameters</h2>"
            + '<div class="table-wrapper">'
            + best_model_params_display_df.to_html(
                index=False,
                classes=["table", "sortable", "table-hyperparams"],
            )
            + "</div>"
        )

        summary_plots = self._summary_plot_order()

        for name in summary_plots:
            fig_or_fn = self.explainer_plots.pop(name, None)
            if fig_or_fn is not None:
                fig = self._resolve_plot_callable(
                    name, fig_or_fn, section="summary/explainer"
                )
                if fig is None:
                    continue
                title = plot_title_map.get(
                    name, name.replace("_", " ").title()
                )
                summary_html += (
                    "<hr>"
                    + self._summary_plot_title_html(title)
                    + add_plot_to_html(fig)
                    + (
                        self._threshold_plot_note_html()
                        if name == "threshold"
                        else ""
                    )
                )
            elif name in self.plots:
                summary_html += "<hr>"
                b64 = encode_image_to_base64(self.plots[name])
                title = plot_title_map.get(
                    name, name.replace("_", " ").title()
                )
                summary_html += (
                    '<div class="plot">'
                    f"{self._summary_plot_title_html(title)}"
                    f'<img src="data:image/png;base64,{b64}" '
                    'style="max-width:90%;max-height:600px;'
                    'border:1px solid #ddd;"/>'
                    "</div>"
                    + (
                        self._threshold_plot_note_html()
                        if name == "threshold"
                        else ""
                    )
                )
            elif name in self.skipped_plot_notes:
                title = plot_title_map.get(
                    name, name.replace("_", " ").title()
                )
                summary_html += self._skipped_plot_note_html(name, title)

        # — Test Summary —
        test_html = (
            header
            + '<div class="table-wrapper">'
            + self.test_result_df.to_html(
                index=False, classes="table sortable"
            )
            + "</div>"
        )
        if self.task_type == "regression":
            try:
                y_true = (
                    pd.Series(self.exp.y_test_transformed)
                    .reset_index(drop=True)
                    .rename("True")
                )
                y_pred = pd.Series(
                    self.best_model.predict(
                        self.exp.X_test_transformed
                    )
                ).rename("Predicted")
                df_tp = pd.concat([y_true, y_pred], axis=1)
                df_tp["Residual"] = df_tp["True"] - df_tp["Predicted"]
                test_html += "<h2>True vs Predicted Values</h2>"
                test_html += (
                    '<div class="table-wrapper" '
                    'style="max-height:400px; overflow-y:auto;">'
                    + df_tp.head(50).to_html(
                        index=False, classes="table sortable"
                    )
                    + "</div>"
                    + add_hr_to_html()
                )
            except Exception as e:
                LOG.warning(
                    f"Could not generate True vs Predicted table: {e}"
                )

        # 5a) Explainer-substituted plots in order
        if self.task_type == "regression":
            test_order = ["predicted_vs_actual", "residuals"]
        else:
            test_order = [
                "confusion_matrix",
                "class_report",
                "roc_auc",
                "pr_auc",
                "test_calibration_curve",
                "lift_curve",
                "cumulative_precision",
            ]
        rendered_test_plots = set()
        for key in test_order:
            fig_or_fn = self.explainer_plots.pop(key, None)
            if fig_or_fn is not None:
                fig = self._resolve_plot_callable(
                    key, fig_or_fn, section="test/explainer"
                )
                if fig is None:
                    continue
                rendered_test_plots.add(key)
                title = plot_title_map.get(
                    key, key.replace("_", " ").title()
                )
                test_html += (
                    f"<h2>{title}</h2>" + add_plot_to_html(fig)
                    + add_hr_to_html()
                )
        # 5b) Remaining PyCaret test plots
        for name, path in self.plots.items():
            # classification: include only the small extras, before
            # skipping anything
            if self.task_type == "classification" and (
                name in {
                    "pr_auc",
                }
            ):
                if name in rendered_test_plots:
                    continue
                title = plot_title_map.get(
                    name, name.replace("_", " ").title()
                )
                b64 = encode_image_to_base64(path)
                test_html += (
                    f"<h2>{title}</h2>"
                    "<div class='plot'>"
                    f"<img src='data:image/png;base64,{b64}' "
                    "style='max-width:90%;max-height:600px;"
                    "border:1px solid #ddd;'/>"
                    "</div>" + add_hr_to_html()
                )
                continue

            # regression: explicitly include the 'error' plot,
            # before skipping
            if self.task_type == "regression" and (
                name in {"error", "residuals"}
            ):
                if name in rendered_test_plots:
                    continue
                title = plot_title_map.get(
                    name, name.replace("_", " ").title()
                )
                b64 = encode_image_to_base64(path)
                test_html += (
                    f"<h2>{title}</h2>"
                    "<div class='plot'>"
                    f"<img src='data:image/png;base64,{b64}' "
                    "style='max-width:90%;max-height:600px;"
                    "border:1px solid #ddd;'/>"
                    "</div>" + add_hr_to_html()
                )
                continue

            # now skip any plots already rendered via test_order
            if name in test_order:
                continue

        # — Feature Importance —
        feature_html = header

        # 6a) PyCaret’s default feature importances
        imputed_data = (
            self.imputed_training_data
            if self.imputed_training_data is not None
            else self.data
        )
        fi_analyzer = FeatureImportanceAnalyzer(
            data=imputed_data,
            target_col=self.target_col,
            task_type=self.task_type,
            output_dir=self.output_dir,
            exp=self.exp,
            best_model=self.best_model,
            max_plot_features=self.plot_feature_limit,
            processed_data=self.imputed_training_data,
            max_shap_rows=self._shap_row_cap,
            polynomial_features=getattr(self, "polynomial_features", False),
        )
        fi_html = fi_analyzer.run()
        # Add a small table to show explainability caps near the Best Model header.
        cap_rows = []
        custom_scope = getattr(fi_analyzer, "shap_scope", None)
        if custom_scope is not None:
            cap_rows.extend([
                ("Custom SHAP rows", f"{custom_scope.used_rows} of {custom_scope.total_rows}"),
                (
                    "Custom SHAP transformed features",
                    f"{custom_scope.used_features} of {custom_scope.total_features}",
                ),
            ])
        elif fi_analyzer.shap_total_features is not None:
            cap_rows.append((
                "Custom SHAP transformed features",
                f"{fi_analyzer.shap_used_features} of {fi_analyzer.shap_total_features}",
            ))
        explainer_scope = getattr(self, "explainer_scope", None)
        if explainer_scope is not None:
            cap_rows.extend([
                (
                    "ExplainerDashboard rows",
                    f"{explainer_scope.used_rows} of {explainer_scope.total_rows}",
                ),
                (
                    "ExplainerDashboard transformed features",
                    f"{explainer_scope.used_features} of {explainer_scope.total_features}",
                ),
            ])
        if getattr(self, "explainer_dashboard_importance_skipped", False):
            cap_rows.append((
                "ExplainerDashboard SHAP/permutation importance",
                "Skipped to avoid duplicate SHAP computation",
            ))
        if getattr(self, "polynomial_features", False):
            cap_rows.append((
                "Polynomial feature cap",
                "Top 15 features and at most 200 rows",
            ))
        if cap_rows:
            capped = []
            for scope in (custom_scope, explainer_scope):
                if scope is not None and (scope.rows_capped or scope.features_capped):
                    capped.append(scope)
            note = ""
            if capped:
                note = (
                    "<p class='report-footnote'>Note: Explainability plots were "
                    "computed on a capped subset of rows and transformed features "
                    "to keep report generation responsive after model training.</p>"
                )
            cap_table = (
                "<div class='table-wrapper'>"
                "<table class='table sortable table-fi-scope'>"
                "<thead><tr><th>Feature Importance Scope</th><th>Count</th></tr></thead>"
                "<tbody>"
                + "".join(
                    f"<tr><td>{label}</td><td>{value}</td></tr>"
                    for label, value in cap_rows
                )
                + "</tbody></table></div>"
                + note
            )
            feature_html += cap_table
        feature_html += fi_html

        # 6b) Explainer SHAP importances
        for key in ["shap_mean", "shap_perm"]:
            fig_or_fn = self.explainer_plots.pop(key, None)
            if fig_or_fn is not None:
                fig = self._resolve_plot_callable(
                    key, fig_or_fn, section="feature importance"
                )
                if fig is None:
                    continue
                # give SHAP plots explicit titles
                title = (
                    "Mean Absolute SHAP Value Impact"
                    if key == "shap_mean"
                    else "Permutation Feature Importance"
                )
                feature_html += (
                    f"<h2>{title}</h2>" + add_plot_to_html(fig)
                    + add_hr_to_html()
                )

        # 6c) PDPs last
        pdp_keys = sorted(
            k for k in self.explainer_plots if k.startswith("pdp__")
        )
        for k in pdp_keys:
            fig_or_fn = self.explainer_plots[k]
            fig = self._resolve_plot_callable(
                k, fig_or_fn, section="pdp"
            )
            if fig is None:
                continue
            # extract feature name
            feature = k.split("__", 1)[1]
            title = f"Partial Dependence for {feature}"
            feature_html += (
                f"<h2>{title}</h2>" + add_plot_to_html(fig)
                + add_hr_to_html()
            )
        # 7) Assemble final HTML (three tabs)
        html = get_html_template()
        html += "<h1>Tabular Learner Experiment Report</h1>"
        html += build_tabbed_html(
            summary_html,
            test_html,
            feature_html,
            explainer_html=None,
            config_html=config_html,
            summary_tab_label=summary_tab_label,
        )
        html += get_feature_metrics_help_modal()
        html += get_html_closing()

        # 8) Write out
        (Path(self.output_dir) / "comparison_result.html").write_text(
            html, encoding="utf-8"
        )
        LOG.info(
            f"HTML report generated at: "
            f"{self.output_dir}/comparison_result.html"
        )

    def save_dashboard(self):
        raise NotImplementedError("Subclasses should implement this method")

    def generate_plots_explainer(self):
        raise NotImplementedError("Subclasses should implement this method")

    def generate_tree_plots(self):
        from explainerdashboard.explainers import RandomForestExplainer
        from sklearn.ensemble import (
            RandomForestClassifier, RandomForestRegressor
        )

        LOG.info("Generating tree plots")
        X_test = self.exp.X_test_transformed.copy()
        y_test = self.exp.y_test_transformed

        if isinstance(
            self.best_model, (RandomForestClassifier, RandomForestRegressor)
        ):
            n_trees = self.best_model.n_estimators
        else:
            LOG.info(
                "Skipping decision-tree explainer plots for unsupported model "
                "type %s.",
                type(self.best_model).__name__,
            )
            return

        explainer = RandomForestExplainer(self.best_model, X_test, y_test)
        for i in range(n_trees):
            fig = explainer.decisiontree_encoded(tree_idx=i, index=0)
            self.trees.append(fig)

    def run(self):
        self.load_data()
        self.setup_pycaret()
        self.train_model()
        self.save_model()
        self.generate_plots()
        self.generate_plots_explainer()
        try:
            self.generate_tree_plots()
        except Exception as exc:
            LOG.warning("Tree plots skipped: %s", exc)
        self.save_html_report()
        # self.save_dashboard()
