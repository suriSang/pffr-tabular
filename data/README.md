# Local Data Requirements

The suite runner starts from the processed tables used by the experiments. Place the required tables under `data/gold/` in a private working directory and run the repository's scripts from there.

- Feature sources and predictor names are defined in `catalog/presets/feature_sets.yaml`.
- Target tables and outcome columns are defined in `catalog/presets/target_sets.yaml`.
- Each table uses `no` as a unique local join key.
- For the manuscript results, use the analysis cohort after applying the study's eligibility and completeness rules. Keep the original analysis ordering for the stratified split and the original label coding. PFFR is the positive class, and robust status is the negative class. Column and model identifiers containing `PF` or `pf` refer to the study's PFFR outcome.
- A private copy of a suite configuration can accept a local `suite.base_experiment.exclude_patients` list when needed. The paper suites in the repository expect the appropriate analysis cohort to be supplied locally.

The first test split is stratified at 15% with seed 2025. The remaining development data are split further within the workflow. The public folder contains only this documentation under `data/`. Study data are available according to the manuscript's Data Availability statement.
