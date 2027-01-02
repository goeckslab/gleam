# Changelog

All notable changes to this repository should be documented in this file.

The format is based on Keep a Changelog, with release tags and archived releases created through the process described in [RELEASE.md](RELEASE.md).

## [Unreleased]

### Added
- Tabular Learner 0.1.7 saves PyCaret's full fitted pipeline (training preprocessing + model) in the model file, with the training target, feature columns and PyCaret version. PyCaret Predictor 3.3.2+4 predicts through that pipeline without a new `setup()`, so training-time preprocessing (e.g. Normalize) is applied exactly; it applies the training column renaming, selects the training features (clear error listing any missing), no longer takes the last column as the target when none is selected, and passes other columns such as IDs through to the predictions. Model files from older Tabular Learner versions still work, with a warning that training preprocessing is not applied; new files still contain the bare estimator for older Predictors.
- Tabular Learner 0.1.6 adds tuning options: number of random-search iterations, grid search, a log-scale penalty search space for regularized linear models (Elastic Net, Lasso, Ridge, Lasso Least Angle, Ridge Classifier, Logistic Regression), and custom JSON grids. The report now lists the search settings and whether the tuned or the untuned model was kept. Defaults reproduce 0.1.5. PyCaret Predictor is re-versioned to 3.3.2+3 (no functional change) because it is released from the same Tool Shed repository directory.
- Image Learner 0.1.8 adds k-fold cross-validation and multi-seed ensembles in a single run, with averaged predictions, per-member metrics, and an ensemble summary in the report and artifacts ZIP.
- Top-level citation metadata via `CITATION.cff` and `codemeta.json`.
- Release and archival guidance for GitHub Releases plus Zenodo.
- Author, maintainer, and third-party provenance documentation.
- Missing and expanded tool-level documentation across the GLEAM tool families.

### Changed
- Rewrote installation guidance to distinguish ToolShed deployment from direct development installs.
- Corrected the Image Learner wrapper path in the manual installation example.
