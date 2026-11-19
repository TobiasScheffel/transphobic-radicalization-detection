# anti-trans-hate-detection

[![CI](https://github.com/TobiasScheffel/anti-trans-hate-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/TobiasScheffel/anti-trans-hate-detection/actions/workflows/ci.yml)

Graded detection of anti-trans hate and online radicalization, from data audit to a production-style model lifecycle.

> **Status:** work in progress. Milestone M0 (scaffold) is in place. No models have been trained yet, so there are no results to report.

> **Content warning:** the datasets used here contain hateful, transphobic and extremist language. This repository never redistributes them and does not quote them.

## Problem
Platforms have to find hateful and radicalizing content at scale while avoiding wrongful enforcement against legitimate speech, including the speech of the communities being targeted. Most detectors answer a yes/no question. Moderation teams need more: how severe is a post, and how far along a path towards radicalization does it sit?

**Guiding questions**
1. At an acceptable false-positive rate, how much transphobic content can each approach catch, and does that hold on a platform the model has never seen?
2. How well can models grade content by radicalization level, and how much of their error comes from annotator disagreement?

The project builds on the author's MSc thesis (University of Potsdam, 2024), which clustered transphobic posts on X into the radicalization states of the VEEM framework. Here the approach moves to supervised, reproducible models on recent, openly documented datasets.

## Data
| Dataset | Role | Access |
|---|---|---|
| TIDEs (FAccT 2025) | Primary: transphobic vs not, four platforms, community-labeled | Open |
| Counter (COLING 2025) | Graded: radicalization level and call for action | On request (optional) |
| HateDay (ACL 2025) | Realistic prevalence check | Gated (optional) |

Provenance, terms of use, checksums and known issues are in [`docs/DATA.md`](docs/DATA.md).

## Approach (planned)
| Milestone | Content | Status |
|---|---|---|
| M0 | Scaffold: packaging, lint, tests, CI | done |
| M1 | Data download, EDA, duplicates, leakage audit, grouped and leave-one-platform-out splits | planned |
| M2 | Baselines: lexicon, TF-IDF + Logistic Regression | planned |
| M3 | Fine-tuned small transformer on CPU (PyTorch / Hugging Face) | planned |
| M4 | Zero-shot NLI classifier and zero-shot grading: quality, latency, cost | planned |
| M5 | Label noise, annotator disagreement and mitigation | planned |
| M6 | Batch inference, model registry, promotion rule, drift monitoring on a held-out platform, retraining, Airflow DAG | planned |
| M7 | Final documentation and model card | planned |

The evaluation protocol (PR-AUC, recall at a fixed false-positive rate, ordinal metrics for graded labels, bootstrap confidence intervals, calibration, error analysis) is described in [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md).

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
src/hate_detection/   Library code
tests/                Unit tests
```

## Documentation
- [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md): specification and milestones
- [`docs/DATA.md`](docs/DATA.md): datasets, provenance and terms of use
- [`docs/decisions.md`](docs/decisions.md): design decisions and their rationale

## Limitations
To be filled in as results come in.

## License
Code: [MIT](LICENSE). Datasets keep their own terms; see [`docs/DATA.md`](docs/DATA.md).
