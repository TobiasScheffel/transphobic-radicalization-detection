# listing-fraud-detection

[![CI](https://github.com/TobiasScheffel/listing-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/TobiasScheffel/listing-fraud-detection/actions/workflows/ci.yml)

End-to-end, reproducible detection of fraudulent listings, from data audit to a production-style model lifecycle.

> **Status:** work in progress. Milestone M0 (scaffold) is in place. No models have been trained yet, so there are no results to report.

## Problem
Marketplaces have to find harmful listings at scale while keeping friction low for legitimate members. This project uses fraudulent job postings as a stand-in for harmful marketplace listings. Both mix free text with structured metadata, are heavily imbalanced and come with imperfect labels.

**Guiding question:** at an acceptable false-positive rate for legitimate listings, how many fraudulent listings can each approach catch, and how robust is that result?

## Approach (planned)
| Milestone | Content | Status |
|---|---|---|
| M0 | Scaffold: packaging, lint, tests, CI | done |
| M1 | Data download, EDA, duplicate detection, leakage audit, grouped split | planned |
| M2 | Baselines: rules, TF-IDF + metadata with Logistic Regression | planned |
| M3 | Fine-tuned small transformer on CPU (PyTorch / Hugging Face) | planned |
| M4 | Zero-shot NLI classifier: quality, latency, cost | planned |
| M5 | Label noise experiments and mitigation | planned |
| M6 | Batch inference, model registry, promotion rule, drift monitoring, retraining, Airflow DAG | planned |
| M7 | Final documentation and model card | planned |

The evaluation protocol (PR-AUC, recall at a fixed false-positive rate, bootstrap confidence intervals, calibration, error analysis) is described in [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md).

## Results
None yet. Every number added here will come from a committed run that can be reproduced with a single `make` target.

## How to run
Requires [uv](https://docs.astral.sh/uv/) and GNU Make. uv installs Python 3.12 if needed.

```bash
make setup   # create .venv from uv.lock
make check   # lint + tests (same as CI)
make help    # list all targets
```

## Repository layout
```
configs/              YAML configs (seeds, paths, model settings)
dags/                 Airflow DAGs (M6)
docs/                 Brief, data card, design decisions
notebooks/            Exploration and optional GPU notebooks
reports/              Metrics (JSON) and figures from real runs
scripts/              Command-line entry points (download, train, evaluate)
src/fraud_detection/  Library code
tests/                Unit tests
```

## Documentation
- [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md): specification and milestones
- [`docs/DATA.md`](docs/DATA.md): datasets, provenance and licenses
- [`docs/decisions.md`](docs/decisions.md): design decisions and their rationale

## Limitations
To be filled in as results come in.

## License
Code: [MIT](LICENSE). Datasets keep their own licenses; see [`docs/DATA.md`](docs/DATA.md).
