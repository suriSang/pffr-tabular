# Physical Function Focused Frailty at Risk (PFFR) Tabular Pipeline

This repository contains the tabular analysis code for a study of physical function-focused frailty at risk (PFFR) screening in community-dwelling Korean older adults. It covers feature selection, three-stage and direct XGBoost modeling, threshold evaluation, percentile bootstrap confidence intervals, calibration assessment, and SHAP-based feature attribution.

The study defines PFFR using slowness, weakness, and physical inactivity. The analysis compares participants who met one or two of these criteria (PFFR) with those who met none (robust). Participants who met all three criteria were excluded from the analysis cohort.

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

The three hierarchical configurations use 51, 12, and 10 candidate or selected predictors plus sex and BMI. The pipeline uses Stage 1 regressors for walking speed, handgrip strength, and weekly physical activity, Stage 2 classifiers for slowness, weakness, and physical inactivity, and a Stage 3 hybrid classifier for PFFR status. The paper model presets use 16 XGBoost threads, which reproduces the archived configuration's effective thread count. See [the suite catalog](catalog/README.md) for evaluation, feature selection, and direct comparison.

## Calculate the reported metrics

Use the individual experiment folder printed by the suite runner. The Stage 3 probability column is `y_proba` for test predictions and `pf_proba` for the development OOF predictions. The evaluation script selects the balanced-accuracy-optimal cutoff from the OOF predictions and applies both this cutoff and 0.50 to test probabilities. It keeps the cutoffs fixed across 1,000 test-set bootstrap resamples (seed 42). Calibration coefficients use the original pre-threshold test probabilities.

```bash
python /path/to/code/scripts/compute_bootstrap_ci.py --predictions /path/to/run/predictions/stage3_predictions.csv --oof-predictions /path/to/run/predictions/stage3_oof_predictions.csv --output /path/to/run/bootstrap_ci.csv --calibration-output /path/to/run/calibration.json
```

For the direct comparison use `predictions/pf_predictions.csv` and `--threshold 0.50`.

## Calculate feature attributions

Running `paper_k51_full.yaml` with `--mode diagnose` creates the development feature ranking with Kernel SHAP. It explains the noisy-OR score built from the three uncalibrated Stage 2 component probabilities, using the validation participants from each of ten development splits as the background and 100 perturbation samples per participant. The post-selection analysis explains the calibrated Stage 2 probabilities of slowness, weakness, and physical inactivity separately for participants in the held-out test set. It uses the stored final-model run, 40 development participants as the background, and 2,048 perturbation samples per held-out participant.

```bash
python /path/to/code/scripts/compute_component_shap.py --run-dir /path/to/final_run --output /path/to/final_run/component_shap_summary.csv
```

The script reads the fitted fold calibrators from the final-model run. It writes component-level aggregate means and ranks for the ten selected predictors. Supplementary Table S9 describes the SHAP implementation for both analyses.

## Citation and outputs

Cite the associated manuscript and the archived software release. The version used in the paper is [v0.2.0 on Zenodo](https://doi.org/10.5281/zenodo.24974936).

Keep data, caches, fitted models, and generated outputs in private storage. The source-code license covers the files in this release.
