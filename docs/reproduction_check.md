# Local verification notes

The starting point was the public main-branch source snapshot at commit
`57d4ed606f4378f93fff4d401d4507a117468e38`. The archived
`data/raw/test_run.jsonl` and both `data/processed/` reference CSVs were kept
unchanged.

## Checks

| Check | Result |
|---|---|
| Install all benchmark and notebook dependencies from requirements.txt (Python 3.12) | PASS |
| pip check | PASS |
| python reproduce.py | PASS |
| Archived benchmark record counts and unique seed/branch/test-set records | PASS (67 total, 61 benchmark) |
| Rebuilt summary and hypothesis CSVs match the committed CSVs numerically | PASS |
| Rebuilt Table II, source-cue shares, H1/H3 intervals and guardrails match the paper | PASS |
| Regenerate both figures in PNG and PDF | PASS |
| Reproduction from an independent minimal layout with no full datasets | PASS |
| Detect an intentionally missing benchmark record in a disposable copy | PASS (nonzero exit, no success report) |
| Notebook: fresh in-process IPython kernel, starting in notebooks/ | PASS (all six code cells) |
| Notebook: fresh in-process IPython kernel, starting at repository root | PASS (all six code cells) |
| Install independent audit requirements and pip check | PASS |
| New training pipeline on bundled sample files | PASS |
| Optional raw/clean feature audit on bundled sample files | PASS |

The published raw log's SHA-256 is:
`5202cfdf3739f3e5f6a46dc22523e65151f72f4979f9e82b4effb9c96e4d98f0`.

## Scope and remaining checks

- Full ISOT and LIAR retraining was not run: the complete datasets are not
  included. Sample training is a smoke test and does not reproduce paper scores.
- The complete original Table III coefficient tables are not in the public
  archive. The independent audit script was tested on sample ISOT data.
  Comparing a new full-data seed-42 fit with the paper remains a separate check.
- This execution environment disallows local TCP/IPC socket binding, so ordinary
  nbconvert kernel startup could not be tested here. All notebook cells were
  actually executed using fresh in-process IPython kernels and the saved
  notebook includes the resulting tables and two figures. The README gives
  the normal Jupyter and nbconvert instructions for a standard local system.
- Docker is not installed in this environment. The same minimal input layout
  and default Python command were tested directly; the Docker image itself was
  not built or started.
