# Reconstructed official-test evaluation

These frozen outputs are from the separate two-day, 100-tree snapshot-versus-history reconstruction. They do not reproduce the original 60-tree results. The prediction, regression, ranking and bootstrap CSVs were supplied by the author; the subgroup error CSV is derived. The evaluation can be checked without model retraining using ../reconstruction/verify_evaluation.py.

## Data attribution
The event IDs and observed final reported-risk values in the paired predictions originate from Izzo et al. (2021), Collision Avoidance Challenge dataset, ESA, Zenodo, https://doi.org/10.5281/zenodo.4463683, listed as CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) by the NLM Dataset Catalog (https://datasetcatalog.nlm.nih.gov/dataset?q=0002193023). Model predictions, errors, and binary higher-risk labels are derived. No raw ESA source CSVs or intermediate feature tables are included.

The original executed audit/summary JSONs, environment export and source-data SHA-256 checksums are pending. See ../reconstruction/author_reported_execution_record.md.
