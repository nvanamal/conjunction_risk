# Execution records supplied by the author

- `history_feature_audit_transcribed.json`: complete JSON text supplied by the author from the executed Phase 1 audit, reformatted for storage.
- `phase2_reviewer1_summary_excerpt.json`: numerical fields transcribed from the author's supplied Phase 2 output. The pasted text ended with a trailing comma following the history average precision; only the supplied fields were retained, and the missing tail was not invented.
- `dataset_sha256.txt`: three SHA-256 values reported from PowerShell Get-FileHash, normalized to lowercase and paired with source basenames; local Windows paths were removed for privacy. The digests identify the author's local input copies; independent byte-level verification requires these exact raw files.

- `requirements_reconstructed.txt`: 58 installed-package pins transcribed from the author-provided pip freeze text, with blank lines removed. The five core package pins agree with the previously reported versions. This is an environment inventory (including unrelated shared-venv packages), not a tested minimal install specification. Python 3.8.0 is separately author-reported. 

The execution records, package inventory and checksums are transcriptions of the author's provided text, not byte-identical copies of the original PyCharm files. No installation or retraining was attempted. These records relate to the separate 100-tree reconstruction, not the original 60-tree analysis.
