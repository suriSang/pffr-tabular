# Contributing

Contributions should stay within the public code boundary of this repository.

Accepted contributions include:

- bug fixes in the experiment runner, model code, diagnostics, or catalog files
- documentation improvements
- small reproducibility or packaging improvements
- examples that use synthetic or explicitly redistributable data

Do not submit:

- raw clinical data
- participant-level processed data
- row-level predictions, probabilities, SHAP values, or model outputs from
  private data
- private ETL configs or lineage reports
- files that reveal source-sheet mappings or non-redistributable schemas beyond
  the public data contract

Before opening a pull request, run:

```bash
python -m py_compile scripts/run_suite.py
python scripts/run_suite.py --help
```

If your change touches shared code, also run the smallest compatible suite or a
local smoke check with non-sensitive data.
