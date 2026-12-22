# Project 2A — reconstructed two-day-horizon validation

This package documents an independent reconstruction for reviewer validation. It does **not** replace or exactly reproduce the original 60-tree analysis in the repository. The reconstruction uses 100 Extra Trees, 45 snapshot predictors and 29 additional history predictors. Its Phase 1 and Phase 2 scripts are transcribed from the author's supplied PyCharm code, with formatting condensed but the analysis logic and original relative paths retained. They have been syntax checked, not independently refitted.

## Inputs and execution

Obtain the ESA Collision Avoidance Challenge dataset from its source:
Izzo, D.; Letizia, F.; Martinez-Heras, J.; Merz, K.; Siminski, J.; Uriot, T. (2021). *Collision Avoidance Challenge dataset*. Zenodo. https://doi.org/10.5281/zenodo.4463683.
The NLM Dataset Catalog records the source dataset license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): https://datasetcatalog.nlm.nih.gov/dataset?q=0002193023. The paired evaluation file includes the source event identifier and reported final-risk label; its prediction and error columns and binary classification labels are derived by the author. No raw train, public-test, private-label or feature-table CSVs are distributed here.

In a local copy of this directory, place `train_data.csv`, `test_data.csv` and `test_data_private.csv` alongside the two scripts. Run:

```powershell
python project2a_reviewer1_phase1_backup.py
python project2a_reviewer1_validation.py
```

The scripts write to `project2a_reviewer1_results/` next to the scripts; this separate directory prevents overwriting the original repository's pipeline outputs. A repeat execution is not needed merely to verify the archived test evaluation. See the published CSVs in [../results/](../results/).

Author-reported execution versions: Python 3.8.0, NumPy 1.24.4, pandas 2.0.3, scikit-learn 1.3.2, matplotlib 3.7.5, joblib 1.3.2. The full PyCharm `pip freeze` export remains to be obtained; this list is not a complete dependency lock.

## Verification without refitting

```powershell
python verify_evaluation.py
```

This checks the official-test files, verifies the author-reported rounded cutoff against labels, regenerates all 2,000 paired bootstrap values, and verifies all ranked budget results and subgroup errors. It does not establish the training quantile from raw training data or verify model fitting.

## Reproducibility status

See [author_reported_execution_record.md](author_reported_execution_record.md) for the audit values and provenance. The actual executed JSON files, full environment export and SHA-256 hashes of the author's input files are pending preservation. Do not substitute generated summaries for the original execution artifacts. See [capture_reproducibility.ps1](capture_reproducibility.ps1) for commands to capture the missing files in the active PyCharm environment without rerunning the models.

This retrospective research is not designed to make operational collision-avoidance or maneuver-planning decisions.
