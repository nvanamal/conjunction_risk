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

Author-reported execution versions: Python 3.8.0, NumPy 1.24.4, pandas 2.0.3, scikit-learn 1.3.2, matplotlib 3.7.5, joblib 1.3.2. The author-supplied [pip freeze inventory](requirements_reconstructed.txt) lists 58 package pins from a shared PyCharm environment; it is not a tested minimal installation specification.

## Verification without refitting

```powershell
python verify_evaluation.py
```

This checks the official-test files, verifies the author-reported cutoff rounded to six decimal places against labels (the full-precision reported cutoff is -7.432315064471351), regenerates all 2,000 paired bootstrap values, and verifies all ranked budget results and subgroup errors. It does not establish the training quantile from raw training data or verify model fitting.

## Reproducibility status

See [author_reported_execution_record.md](author_reported_execution_record.md) for the audit values and provenance. The [Phase 1 audit transcription](history_feature_audit_transcribed.json), [Phase 2 summary excerpt](phase2_reviewer1_summary_excerpt.json), [package inventory](requirements_reconstructed.txt), and [dataset checksums](dataset_sha256.txt) are archived from author-supplied execution text; see [execution-record provenance](execution_records_provenance.md). The full-precision threshold agrees with all 2,167 test labels (197 positives). The source JSON files were not supplied as byte-identical files and the Phase 2 paste omitted its tail. The input hashes have not been independently recomputed from raw bytes. See [capture_reproducibility.ps1](capture_reproducibility.ps1) for optional capture of the original files without rerunning models.

This retrospective research is not designed to make operational collision-avoidance or maneuver-planning decisions.
