# anti-trans-hate-detection

[![CI](https://github.com/TobiasScheffel/anti-trans-hate-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/TobiasScheffel/anti-trans-hate-detection/actions/workflows/ci.yml)

Graded detection of anti-trans hate and online radicalization, from data audit to a production-style model lifecycle.

> **Status:** work in progress. M0–M3 are done: scaffold, data and leakage audit, baselines, modern encoders.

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
| M1 | Data download, EDA, duplicates, leakage audit, grouped and leave-one-platform-out splits | done |
| M2 | Baselines: trivial, metadata reference, two lexicons, TF-IDF + LogReg (with and without platform reweighting) | done |
| M3 | Modern encoder (mmBERT-small) fine-tuned on CPU; frozen-embedding baselines (mmBERT, Qwen3-Embedding); 3 seeds and LP-FT | done |
| M4 | LLM safety classifiers with a written, graded policy (Qwen3Guard, gpt-oss-safeguard) | planned |
| M5 | Retrieval-augmented classification: policy sections and similar labeled examples | planned |
| M6 | Label noise, annotator disagreement, confident learning, owner audit | planned |
| M7 | Production lifecycle: cascade, model registry, promotion rule, drift monitoring, retraining, Airflow DAG | planned |
| M8 | Multimodal extension (images, speech), if a suitable dataset is accessible | optional |
| M9 | Final documentation and model card | planned |

The evaluation protocol (PR-AUC, recall at a fixed false-positive rate, ordinal metrics for graded labels, bootstrap confidence intervals, calibration, error analysis) is described in [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md).

## Results
Every number here comes from a committed run: `make audit` (M1), `make train-baseline evaluate` (M2) and `make train-encoder embed-baseline evaluate-encoder` (M3). 95% bootstrap CIs in brackets.

**Baselines and encoders** ([`reports/m2/REPORT.md`](reports/m2/REPORT.md), [`reports/m3/REPORT.md`](reports/m3/REPORT.md)). In-distribution = grouped random split (test n = 525, 43.0% transphobic). Unseen platform = mean over the four leave-one-platform-out rotations.

| Model | PR-AUC (in-distribution) | ROC-AUC (in-distribution) | ROC-AUC, unseen platform (mean / worst) |
|---|---|---|---|
| Trivial (prior) | 0.430 | 0.500 | 0.500 / 0.500 |
| Metadata only (reference, not deployable) | 0.771 [0.718, 0.819] | 0.859 | 0.472 / 0.389 |
| Lexicon: curated | 0.491 [0.439, 0.537] | 0.558 | 0.538 / 0.525 |
| Lexicon: HurtLex | 0.485 [0.428, 0.544] | 0.546 | 0.594 / 0.548 |
| TF-IDF + LogReg | 0.859 [0.813, 0.899] | 0.890 | 0.702 / 0.641 |
| TF-IDF + LogReg, platform-reweighted | 0.832 [0.779, 0.874] | 0.865 | 0.684 / 0.642 |
| mmBERT-small frozen + LogReg | 0.799 [0.741, 0.854] | 0.867 | 0.703 / 0.616 |
| Qwen3-Embedding-0.6B frozen + LogReg | 0.863 [0.819, 0.901] | 0.896 | **0.750** / 0.625 |
| mmBERT-small fine-tuned (seed 42) | **0.877** [0.833, 0.915] | **0.905** | 0.663 / 0.583 |
| mmBERT-small fine-tuned, 3 seeds: mean [min, max] | 0.870 [0.867, 0.877] | 0.901 [0.897, 0.905] | 0.686 [0.663, 0.702] / 0.618 |
| mmBERT-small LP-FT, 3 seeds: mean [min, max] | 0.876 [0.866, 0.881] | 0.902 [0.899, 0.904] | 0.681 [0.667, 0.691] / 0.621 |

Key findings:
- **Reading the text helps, but much of the in-distribution score is platform-specific.** TF-IDF beats metadata-only by +0.088 PR-AUC (paired CI [+0.044, +0.129]), but its ROC-AUC drops from 0.890 to 0.702 on a platform it has not seen.
- **Keyword lists are weak** (PR-AUC ≈ 0.49 vs a 0.43 positive rate): most transphobic posts contain no slur.
- **Platform reweighting moves errors between platforms but does not improve generalization**, and **label-shift EM fails** under these platform differences (D-008, D-011).
- **No baseline over-flags trans community spaces** relative to other Reddit communities (D-009); the slice is small.
- **Fine-tuning wins slightly in distribution, frozen embeddings generalize best** (D-015, D-016). Fine-tuned mmBERT is best on the random split but not significantly better than TF-IDF; on unseen platforms it is on par with TF-IDF across three seeds, while frozen Qwen3 embeddings beat every fine-tuned run. LP-FT gives no consistent gain. The hardest misses from M2 stay unsolved by all encoders.
- **Seed variation is as large as many model differences** on this dataset (ROC-AUC 0.663–0.702 on unseen platforms for the same fine-tuning setup), so fine-tuned models are compared over three seeds.

**Data audit (M1, `make audit`).** In TIDEs the label depends strongly on the platform: 86.1% of Truth Social items are labeled transphobic versus 6.3% of Reddit items. A logistic regression on the platform alone, without reading any text, reaches ROC-AUC 0.854. Text models therefore use text only and are also evaluated leave-one-platform-out. Details: [`reports/m1/REPORT.md`](reports/m1/REPORT.md).

## How to run
Requires [uv](https://docs.astral.sh/uv/) and GNU Make. uv installs Python 3.12 if needed.

```bash
make setup   # create .venv from uv.lock
make check   # lint + tests (same as CI)
make audit   # download TIDEs, deduplicate, split, audit -> reports/m1/
make train-baseline evaluate   # M2 baselines -> reports/m2/ (~5 min on CPU)
make train-encoder embed-baseline evaluate-encoder   # M3 -> reports/m3/ (~1 h on CPU)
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
