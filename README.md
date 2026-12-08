# Physical Frailty Tabular Pipeline

This is the code for the post-ETL experiments in the V4 physical function-focused frailty at risk (PFFR) manuscript. It covers feature selection, three-stage and direct XGBoost modeling, threshold evaluation, percentile bootstrap intervals, calibration assessment, and feature attribution.

The release contains code, configuration, and documentation. See [the data requirements](data/README.md) for the locally supplied processed tables.

## Install

Use Python 3.11 or later. The public workflow was checked with Python 3.13 and the package versions in `requirements-lock.txt`.

```bash
python -m venv .venv
# Activate the environment for your platform.
python -m pip install -r requirements-lock.txt
```

## Run the paper experiments

Run the commands from a private working directory containing your own `data/gold/` tables. Replace `/path/to/code` with the repository path. Choose a local output directory for the run artifacts.

```bash
python /path/to/code/scripts/run_suite.py --config /path/to/code/catalog/suites/paper_k10_final.yaml --mode diagnose --output run_outputs
```

The three hierarchical configurations use 51, 12, and 10 candidate or selected predictors plus sex and BMI. The pipeline uses Stage 1 regressors for walking speed, grip strength, and physical activity, Stage 2 classifiers for slowness, weakness, and inactivity, and a Stage 3 hybrid classifier for PFFR. The paper model presets use 16 XGBoost threads, which reproduces the archived configuration's effective thread count. See [the suite catalog](catalog/README.md) for evaluation, feature selection, and direct comparison.

## Calculate the reported metrics

Use the individual experiment folder printed by the suite runner. The Stage 3 probability column is `y_proba` for test predictions and `pf_proba` for the development OOF predictions. The evaluation script selects the balanced-accuracy-optimal cutoff from the OOF predictions and applies both this cutoff and 0.50 to test probabilities. It keeps the cutoffs fixed across 1,000 test-set bootstrap resamples (seed 42). Calibration coefficients use the original pre-threshold test probabilities.

```bash
python /path/to/code/scripts/compute_bootstrap_ci.py --predictions /path/to/run/predictions/stage3_predictions.csv --oof-predictions /path/to/run/predictions/stage3_oof_predictions.csv --output /path/to/run/bootstrap_ci.csv --calibration-output /path/to/run/calibration.json
```

For the direct comparison use `predictions/pf_predictions.csv` and `--threshold 0.50`.

## Calculate feature attributions

Running `paper_k51_full.yaml` in diagnosis mode creates the development feature ranking with Kernel SHAP. It explains the noisy-OR score built from the three uncalibrated Stage 2 probabilities, using the validation participants from each of ten development splits as the background and 100 samples per participant. The post-selection component analysis uses the stored final-model run, the calibrated Stage 2 probabilities, 40 development participants as the background, and 2,048 samples per held-out participant.

```bash
python /path/to/code/scripts/compute_component_shap.py --run-dir /path/to/final_run --output /path/to/final_run/component_shap_summary.csv
```

The script reads the fitted fold calibrators that you created for the individual diagnosis run. It writes component-level aggregate means and ranks for the ten selected predictors. The paper's naming and additional SHAP settings are described in Supplementary Table S9.

## Citation and outputs

Cite the associated manuscript and the software release. Update `CITATION.cff` with the finalized authors and repository URL before publication.

Keep data, caches, fitted models, and generated outputs in private storage. The source-code license covers the files in this release.
