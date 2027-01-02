import argparse
import logging

import pandas as pd
from classification_metrics import weighted_ovr_pr_auc as _weighted_ovr_pr_auc
from model_io import read_model_file, sanitize_column_names, select_features
from pycaret.classification import ClassificationExperiment
from pycaret.regression import RegressionExperiment
from utils import (
    build_tabbed_html,
    encode_image_to_base64,
    get_html_closing,
    get_html_template,
)


LOG = logging.getLogger(__name__)


MULTICLASS_UNAVAILABLE_PYCARET_PLOTS = {
    "calibration",
    "rfe",
    "threshold",
}


def _should_skip_pycaret_plot(plot_name, exp):
    return (
        getattr(exp, "is_multiclass", False)
        and plot_name in MULTICLASS_UNAVAILABLE_PYCARET_PLOTS
    )


def pr_auc_curve_score(y_true, y_score):
    return _weighted_ovr_pr_auc(y_true, y_score)


def _add_pr_auc_metric_if_supported(exp):
    if getattr(exp, "is_multiclass", False):
        LOG.info(
            "Skipping PyCaret custom PR-AUC metric for multiclass "
            "classification."
        )
        return False
    exp.add_metric(id='PR-AUC',
                   name='PR-AUC',
                   target='pred_proba',
                   score_func=pr_auc_curve_score)
    return True


LEGACY_MODEL_WARNING = (
    "This model file holds only the fitted estimator (Tabular Learner 0.1.6 "
    "or earlier). Training-time preprocessing such as normalization, "
    "outlier or multicollinearity removal is NOT applied to this data; "
    "retrain with Tabular Learner 0.1.7 or later for exact predictions."
)


class PyCaretModelEvaluator:
    experiment_class = None

    def __init__(self, model_path, task, target):
        self.model_path = model_path
        self.task = task.lower()
        self.loaded = read_model_file(model_path)
        self.model = self.loaded.model
        self.target = target if target not in (None, "None", "") else None
        self.notes = []
        if not self.loaded.has_pipeline:
            LOG.warning(LEGACY_MODEL_WARNING)
            self.notes.append(LEGACY_MODEL_WARNING)

    def _target_column(self, data):
        """Name of the selected target column, or None."""
        if not self.target:
            return None
        return data.columns.to_list()[int(self.target) - 1]

    def _pipeline_inputs(self, data):
        """Features for the saved pipeline, passthrough columns, target values.

        Columns are renamed as in training, the training features are
        selected (missing ones raise a clear error), and every other column
        except the target is passed through to the predictions output.
        """
        target_col = self._target_column(data)
        y = data[target_col] if target_col is not None else None
        features, others = select_features(
            data, self.loaded.feature_columns or []
        )
        if target_col is not None:
            others = others.drop(
                columns=[sanitize_column_names([target_col])[0]],
                errors="ignore",
            )
        return features, others, y

    def _predict_with_pipeline(self, data):
        features, others, y = self._pipeline_inputs(data)
        exp = self.experiment_class()
        preds = exp.predict_model(self.loaded.pipeline, data=features,
                                  verbose=False)
        pred_cols = [c for c in preds.columns if c.startswith("prediction_")]
        out = pd.concat(
            [others.reset_index(drop=True),
             features.reset_index(drop=True),
             preds[pred_cols].reset_index(drop=True)],
            axis=1,
        )
        if y is not None:
            target_name = self.loaded.target or str(y.name)
            out.insert(len(others.columns), target_name, y.reset_index(drop=True))
        return out, features, y

    def _evaluation_experiment(self, features, y, **setup_kwargs):
        """Experiment over data already transformed by the saved preprocessing.

        setup(preprocess=False) keeps PyCaret from adding its own imputation,
        encoding or scaling, so metrics and plots see exactly the features
        the trained estimator saw during training.
        """
        transformed = self.loaded.pipeline[:-1].transform(features)
        target_name = self.loaded.target or str(y.name)
        frame = transformed.reset_index(drop=True)
        frame[target_name] = y.reset_index(drop=True)
        exp = self.experiment_class()
        exp.setup(frame, target=target_name, test_data=frame, index=False,
                  preprocess=False, **setup_kwargs)
        return exp

    def evaluate(self, data_path):
        """Evaluate the model using the specified data."""
        raise NotImplementedError("Subclasses must implement this method")


class ClassificationEvaluator(PyCaretModelEvaluator):
    experiment_class = ClassificationExperiment
    plots = ['confusion_matrix', 'auc', 'threshold', 'pr',
             'error', 'class_report', 'learning', 'calibration',
             'vc', 'dimension', 'manifold', 'rfe', 'feature',
             'feature_all']

    def _plot(self, exp, model):
        plot_paths = {}
        for plot_name in self.plots:
            try:
                if _should_skip_pycaret_plot(plot_name, exp):
                    LOG.info(
                        "Skipping PyCaret %s plot for multiclass "
                        "classification.",
                        plot_name,
                    )
                    continue
                if plot_name == 'auc' and not exp.is_multiclass:
                    plot_path = exp.plot_model(model,
                                               plot=plot_name,
                                               save=True,
                                               plot_kwargs={
                                                   'micro': False,
                                                   'macro': False,
                                                   'per_class': False,
                                                   'binary': True})
                    plot_paths[plot_name] = plot_path
                    continue

                plot_path = exp.plot_model(model,
                                           plot=plot_name, save=True)
                plot_paths[plot_name] = plot_path
            except Exception as e:
                LOG.warning(
                    "Could not generate optional PyCaret plot %s: %s",
                    plot_name,
                    e,
                )
                continue
        return plot_paths

    def evaluate(self, data_path):
        metrics = None
        plot_paths = {}
        data = pd.read_csv(data_path, engine='python', sep=None)
        if self.loaded.has_pipeline:
            predictions, features, y = self._predict_with_pipeline(data)
            if y is not None:
                exp = self._evaluation_experiment(features, y)
                _add_pr_auc_metric_if_supported(exp)
                exp.predict_model(self.model)
                metrics = exp.pull()
                plot_paths = self._plot(exp, self.model)
                generate_html_report(plot_paths, metrics, self.notes)
            return predictions, metrics, plot_paths

        if self.target:
            exp = ClassificationExperiment()
            names = data.columns.to_list()
            LOG.info(f"Column names: {names}")
            target_index = int(self.target) - 1
            target_name = names[target_index]
            exp.setup(data, target=target_name, test_data=data, index=False)
            _add_pr_auc_metric_if_supported(exp)
            predictions = exp.predict_model(self.model)
            metrics = exp.pull()
            plot_paths = self._plot(exp, self.model)
            generate_html_report(plot_paths, metrics, self.notes)

        else:
            exp = ClassificationExperiment()
            exp.setup(data, target=None, test_data=data, index=False)
            predictions = exp.predict_model(self.model, data=data)

        return predictions, metrics, plot_paths


class RegressionEvaluator(PyCaretModelEvaluator):
    experiment_class = RegressionExperiment
    plots = ['residuals', 'error', 'cooks',
             'learning', 'vc', 'manifold',
             'rfe', 'feature', 'feature_all']

    def _plot(self, exp, model):
        plot_paths = {}
        for plot_name in self.plots:
            try:
                plot_path = exp.plot_model(model,
                                           plot=plot_name, save=True)
                plot_paths[plot_name] = plot_path
            except Exception as e:
                LOG.warning(
                    "Could not generate optional PyCaret plot %s: %s",
                    plot_name,
                    e,
                )
                continue
        return plot_paths

    def evaluate(self, data_path):
        metrics = None
        plot_paths = {}
        data = pd.read_csv(data_path, engine='python', sep=None)
        if self.loaded.has_pipeline:
            predictions, features, y = self._predict_with_pipeline(data)
            if y is not None:
                exp = self._evaluation_experiment(features, y)
                exp.predict_model(self.model)
                metrics = exp.pull()
                plot_paths = self._plot(exp, self.model)
                generate_html_report(plot_paths, metrics, self.notes)
            return predictions, metrics, plot_paths

        if self.target:
            names = data.columns.to_list()
            target_index = int(self.target) - 1
            target_name = names[target_index]
            exp = RegressionExperiment()
            exp.setup(data, target=target_name, test_data=data, index=False)
            predictions = exp.predict_model(self.model)
            metrics = exp.pull()
            plot_paths = self._plot(exp, self.model)
            generate_html_report(plot_paths, metrics, self.notes)
        else:
            exp = RegressionExperiment()
            exp.setup(data, target=None, test_data=data, index=False)
            predictions = exp.predict_model(self.model, data=data)

        return predictions, metrics, plot_paths


def generate_html_report(plots, metrics, notes=None):
    """Generate an HTML evaluation report."""
    notes_html = "".join(
        f"<p class='report-footnote'><strong>Note:</strong> {n}</p>"
        for n in (notes or [])
    )
    plots_html = ""
    for plot_name, plot_path in plots.items():
        encoded_image = encode_image_to_base64(plot_path)
        plots_html += f"""
        <div class="plot">
            <h3>{plot_name.capitalize()}</h3>
            <img src="data:image/png;base64,{encoded_image}" alt="{plot_name}">
        </div>
        <hr>
        """

    metrics_html = metrics.to_html(index=False, classes="table")

    html_content = (
        get_html_template()
        + "<h1>Model Evaluation Report</h1>"
        + build_tabbed_html(
            "<h2>Metrics</h2>" + notes_html
            + "<div class='table-wrapper'>" + metrics_html + "</div>",
            "<h2>Plots</h2>" + plots_html,
            None,
            summary_tab_label="Metrics",
            test_tab_label="Plots",
        )
        + get_html_closing()
    )

    # Save HTML report
    with open("evaluation_report.html", "w") as html_file:
        html_file.write(html_content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a PyCaret model stored in HDF5 format.")
    parser.add_argument("--model_path",
                        type=str,
                        help="Path to the HDF5 model file.")
    parser.add_argument("--data_path",
                        type=str,
                        help="Path to the evaluation data CSV file.")
    parser.add_argument("--task",
                        type=str,
                        choices=["classification", "regression"],
                        help="Specify the task: classification or regression.")
    parser.add_argument("--target",
                        default=None,
                        help="Column number of the target")
    args = parser.parse_args()

    if args.task == "classification":
        evaluator = ClassificationEvaluator(
            args.model_path, args.task, args.target)
    elif args.task == "regression":
        evaluator = RegressionEvaluator(
            args.model_path, args.task, args.target)
    else:
        raise ValueError(
            "Unsupported task type. Use 'classification' or 'regression'.")

    predictions, metrics, plots = evaluator.evaluate(args.data_path)

    predictions.to_csv("predictions.csv", index=False)
