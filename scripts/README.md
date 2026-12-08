# Command-Line Scripts

Run the scripts from your private analysis working directory. Use absolute paths for the scripts and configurations if the code is in another folder.

| Script | Purpose |
| --- | --- |
| `run_suite.py` | Expand and run the requested suite. Use `--mode diagnose` to produce saved splits and the configured diagnostics. |
| `select_feature_count.py` | Calculate one-standard-error feature counts from backward-elimination development summaries. |
| `compute_bootstrap_ci.py` | Calculate point estimates and percentile test-set CIs from prediction CSVs. Supply OOF predictions to select the BA-optimal cutoff. Pass `--calibration-output` to estimate the intercept and slope jointly on the logit probability scale. |
| `compute_component_shap.py` | Calculate the S8 aggregate Kernel SHAP attributions from the local final-model diagnosis run and its fitted fold calibrators. |

See [the repository README](../README.md) for example invocations and [the data requirements](../data/README.md) for the expected local inputs.
