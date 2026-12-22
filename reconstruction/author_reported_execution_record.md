# Reconstruction execution record — author-reported values

These values were supplied by the author from earlier PyCharm outputs. This note is **not** a copy of the original `history_feature_audit.json` or `phase2_reviewer1_summary.json`; those original files should be archived when supplied.

| Phase 1 audit field | Author-reported value |
|---|---:|
| Cutoff (days) | 2.0 |
| Training CDM rows | 162,634 |
| Public-test CDM rows | 24,484 |
| Private-label rows | 2,167 |
| Eligible training events | 11,942 |
| Official-test events | 2,167 |
| Mean training history count | 9.3735555 |
| Mean official-test history count | 11.2985695 |
| Training post-snapshot temporal violations | 0 |
| Test post-snapshot temporal violations | 0 |

Phase 2 training-derived 90th-percentile threshold, reported at full precision: **-7.432315064471351 log10-risk units**. Independently checked against all 2,167 paired evaluation rows: every supplied higher-risk label agrees with applying this threshold; 197 events are positive. The training quantile has not been independently recomputed from the raw training data.

| Reported execution software | Version |
|---|---|
| Python | 3.8.0 |
| NumPy | 1.24.4 |
| pandas | 2.0.3 |
| scikit-learn | 1.3.2 |
| matplotlib | 3.7.5 |
| joblib | 1.3.2 |

The author-supplied Phase 1 audit text, Phase 2 summary excerpt, 58-package inventory and three SHA-256 hashes are now archived here. See [execution_records_provenance.md](execution_records_provenance.md). The byte-identical original JSON files and omitted Phase 2 tail have not been supplied. Raw input hashes have not been independently recomputed. These are distinct from the unrecovered original notebook environment.
