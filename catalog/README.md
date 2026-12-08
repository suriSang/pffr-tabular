# Paper Experiment Catalog

The suites use three preset catalogs for features, targets, and model settings. Paths for the user's tables are relative to the private working directory.

| Suite | Purpose |
| --- | --- |
| `paper_k51_full.yaml` | Full hierarchical evaluation and development Kernel SHAP ranking |
| `paper_k51_backward.yaml` | Backward elimination over the 51 ranked candidate features |
| `paper_k12_reduced.yaml` | Reduced hierarchical model with 12 selected predictors |
| `paper_k12_exhaustive.yaml` | Exhaustive subset evaluation of the reduced candidate set |
| `paper_k10_final.yaml` | Final hierarchical model with ten selected predictors |
| `paper_direct_k51_backward.yaml` | Backward elimination for the direct comparison |
| `paper_direct_k12_exhaustive.yaml` | Exhaustive subset evaluation for the direct comparison |
| `paper_direct_k10_final.yaml` | Selected direct comparison model from experiment 4041 |

Sex and BMI are included as prespecified covariates throughout and are excluded from the candidate-feature counts. Backward and exhaustive selection use development validation splits with seeds 20–29. The exhaustive suites evaluate all nonempty subsets of twelve candidates and are computationally intensive.

Run the backward-elimination suite first, then pass its suite output directory to `scripts/select_feature_count.py` with `--metrics roc` for the smallest feature count in the contiguous one-standard-error region containing the best-performing model. The catalog includes the selected subsets used in the manuscript so the final evaluations can also be run directly.

The files under `suites/example/` document generic suite options.
