# transphobic-radicalization-detection

[![CI](https://github.com/TobiasScheffel/transphobic-radicalization-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/TobiasScheffel/transphobic-radicalization-detection/actions/workflows/ci.yml)

Graded detection of anti-trans hate and online radicalization, from data audit to a production-style model lifecycle.

> **Status:** work in progress. M0–M4 are done: scaffold, data and leakage audit, baselines, modern encoders, policy-based LLM classifiers, and a second policy construct based on VEEM radicalization stages. An owner-labelled golden set (M6) is in progress.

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

## Approach
| Milestone | Content | Status |
|---|---|---|
| M0 | Scaffold: packaging, lint, tests, CI | done |
| M1 | Data download, EDA, duplicates, leakage audit, grouped and leave-one-platform-out splits | done |
| M2 | Baselines: trivial, metadata reference, two lexicons, TF-IDF + LogReg (with and without platform reweighting) | done |
| M3 | Modern encoder (mmBERT-small) fine-tuned on CPU; frozen-embedding baselines (mmBERT, Qwen3-Embedding); 3 seeds and LP-FT | done |
| M4 | LLM safety classifiers with a written, graded policy (Qwen3Guard, Qwen3-1.7B, gpt-oss-safeguard); reasoning-effort pilot; second policy construct (VEEM radicalization stages) | done |
| M5 | Retrieval-augmented classification: policy sections and similar labeled examples | planned |
| M6 | Label noise, annotator disagreement, confident learning, owner-labelled golden set | in progress |
| M7 | Production lifecycle: cascade, model registry, promotion rule, drift monitoring, retraining, Airflow DAG | planned |
| M8 | Multimodal extension (images, speech), if a suitable dataset is accessible | optional |
| M9 | Final documentation and model card | planned |

The evaluation protocol (PR-AUC, recall at a fixed false-positive rate, ordinal metrics for graded labels, bootstrap confidence intervals, calibration, error analysis) is described in [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md).

## Results
Every number here comes from a committed run: `make audit` (M1), `make train-baseline evaluate` (M2), `make train-encoder embed-baseline evaluate-encoder` (M3) and `make score-llm evaluate-llm` (M4). The gpt-oss-safeguard-20b rows are **GPU-notebook results** (Kaggle, `notebooks/m4_gpt_oss_safeguard_kaggle.ipynb`) that `make` on CPU does not reproduce; `make evaluate-llm` includes them once their levels are imported with `scripts/import_safeguard.py`. 95% bootstrap CIs in brackets.

**Baselines and encoders** ([`reports/m2/REPORT.md`](reports/m2/REPORT.md), [`reports/m3/REPORT.md`](reports/m3/REPORT.md)). In-distribution = grouped random split (test n = 525, 43.0% transphobic). Unseen platform = mean over the four leave-one-platform-out rotations.

| Model | PR-AUC (in-distribution) | ROC-AUC (in-distribution) | ROC-AUC, unseen platform (mean / worst) |
|---|---|---|---|
| Trivial (prior) | 0.430 | 0.500 | 0.500 / 0.500 |
| Metadata only (reference, not deployable) | 0.771 [0.718, 0.819] | 0.859 | 0.472 / 0.389 |
| Lexicon: curated¹ | 0.491 [0.439, 0.537] | 0.558 | 0.538 / 0.525 |
| Lexicon: HurtLex | 0.485 [0.428, 0.544] | 0.546 | 0.594 / 0.548 |
| TF-IDF + LogReg | 0.859 [0.813, 0.899] | 0.890 | 0.702 / 0.641 |
| TF-IDF + LogReg, platform-reweighted | 0.832 [0.779, 0.874] | 0.865 | 0.684 / 0.642 |
| mmBERT-small frozen + LogReg | 0.799 [0.741, 0.854] | 0.867 | 0.703 / 0.616 |
| Qwen3-Embedding-0.6B frozen + LogReg | 0.863 [0.819, 0.901] | 0.896 | **0.750** / 0.625 |
| mmBERT-small fine-tuned (seed 42) | **0.877** [0.833, 0.915] | **0.905** | 0.663 / 0.583 |
| mmBERT-small fine-tuned, 3 seeds: mean [min, max] | 0.870 [0.867, 0.877] | 0.901 [0.897, 0.905] | 0.686 [0.663, 0.702] / 0.618 |
| mmBERT-small LP-FT, 3 seeds: mean [min, max] | 0.876 [0.866, 0.881] | 0.902 [0.899, 0.904] | 0.681 [0.667, 0.691] / 0.621 |

¹ The curated term list is not published, because it is a list of slurs that could be misused; the author decides case by case whether to share it for research (D-025). Without it, `make` skips this baseline and reproduces all other rows.

Key findings:
- **Reading the text helps, but much of the in-distribution score is platform-specific.** TF-IDF beats metadata-only by +0.088 PR-AUC (paired CI [+0.044, +0.129]), but its ROC-AUC drops from 0.890 to 0.702 on a platform it has not seen.
- **Keyword lists are weak** (PR-AUC ≈ 0.49 vs a 0.43 positive rate): most transphobic posts contain no slur.
- **Platform reweighting moves errors between platforms but does not improve generalization**, and **label-shift EM fails** under these platform differences (D-008, D-011).
- **No baseline over-flags trans community spaces** relative to other Reddit communities (D-009); the slice is small.
- **Fine-tuning wins slightly in distribution, frozen embeddings generalize best** (D-015, D-016). Fine-tuned mmBERT is best on the random split but not significantly better than TF-IDF; on unseen platforms it is on par with TF-IDF across three seeds, while frozen Qwen3 embeddings beat every fine-tuned run. LP-FT gives no consistent gain. The hardest misses from M2 stay unsolved by all encoders.
- **Seed variation is as large as many model differences** on this dataset (ROC-AUC 0.663–0.702 on unseen platforms for the same fine-tuning setup), so fine-tuned models are compared over three seeds.

**Policy-based LLM classifiers, zero-shot (M4)** ([`reports/m4/REPORT.md`](reports/m4/REPORT.md)). The models read our written, graded policy ([`configs/policies/anti_trans_hate_v1.md`](configs/policies/anti_trans_hate_v1.md), levels AT0–AT3) and never see a TIDEs label. Operating point = threshold chosen on validation for ≤5% FPR, applied to test.

| Model | PR-AUC (in-distribution) | Operating point: recall / FPR (in-distribution) | ROC-AUC, unseen platform (mean / worst) | Recall @5% FPR, unseen platform (mean) | Speed |
|---|---|---|---|---|---|
| TF-IDF + LogReg (trained, for reference) | **0.859** [0.813, 0.899] | 0.527 / 0.037 | 0.702 / 0.641 | 0.165 | – |
| mmBERT-small fine-tuned, seed 42 (trained, for reference) | **0.877** [0.833, 0.915] | 0.580 / 0.057 | 0.663 / 0.583 | 0.133 | – |
| Qwen3Guard-Gen-0.6B, built-in generic policy | 0.706 [0.642, 0.774] | 0.226 / 0.064 | 0.745 / 0.579 | 0.166 | 0.51 s/post (CPU) |
| Qwen3-1.7B + our policy | 0.767 [0.709, 0.829] | 0.257 / 0.030 | **0.765** / 0.611 | 0.244 | 0.84 s/post (CPU) |
| gpt-oss-safeguard-20b + our policy (GPU notebook) | 0.703 [0.648, 0.754] | **0.584 / 0.054** | 0.713 / **0.644** | **0.326** | 4.4 s/post (one T4) |

Key findings (D-020):
- **Trained models still rank best in distribution**, but **zero-shot policy models generalize to unseen platforms at least as well** as anything trained on TIDEs, because they cannot learn the platform shortcut.
- **gpt-oss-safeguard is a strong decision rule, not a ranker.** It answers one of four levels, so ranking metrics (PR-AUC, ROC-AUC) understate it. As a classifier it matches fine-tuned mmBERT's operating point without any training, has the best recall at 5% FPR on unseen platforms, and catches 10 of the 25 transphobic posts that TF-IDF ranked lowest.
- **Its graded levels are informative:** 88–95% of posts at AT1–AT3 are labelled transphobic, versus 24% at AT0. It applies the policy more strictly than the TIDEs annotators (flags 28% of posts; 43% are labelled transphobic).
- **A written policy beats a generic guard:** Qwen3-1.7B with our policy outperforms Qwen3Guard (+0.062 PR-AUC, CI [+0.006, +0.113]).
- **Over-enforcement on trans community spaces is low but not zero for gpt-oss-safeguard** (4 of 63 non-transphobic posts in the in-distribution slice); the slice is small.
- **Two policy constructs, compared (M4c, D-022):** under a second policy that grades the VEEM radicalization stage (from the author's thesis), gpt-oss-safeguard's binary decisions agree with the AT policy on 94.3% of posts (Cohen's kappa 0.862). The VEEM stages grade more cleanly (share labelled transphobic 22.6% → 81.5% → 91.8% across stages 0–2), and only the larger model uses the *interventions* category (217 posts; Qwen3-1.7B: none). Details: [`reports/m4c/CONSTRUCTS.md`](reports/m4c/CONSTRUCTS.md).
- **More reasoning does not help here:** in a pre-registered paired pilot on 500 train/validation posts (GPU notebook), medium reasoning effort matched low effort (balanced accuracy 0.751 vs 0.752, difference CI [−0.020, +0.018]) at 3.7× the GPU time (D-021).
- **Scores of confident LLMs saturate:** P(hate) rounded to exactly 1.0 for 1,303 posts, which made low-FPR metrics collapse until scores were switched to log-odds (D-019).

**Data audit (M1, `make audit`).** In TIDEs the label depends strongly on the platform: 86.1% of Truth Social items are labeled transphobic versus 6.3% of Reddit items. A logistic regression on the platform alone, without reading any text, reaches ROC-AUC 0.854. Text models therefore use text only and are also evaluated leave-one-platform-out. Details: [`reports/m1/REPORT.md`](reports/m1/REPORT.md).

## How to run
Requires [uv](https://docs.astral.sh/uv/) and GNU Make. uv installs Python 3.12 if needed.

```bash
make setup   # create .venv from uv.lock
make check   # lint + tests (same as CI)
make audit   # download TIDEs, deduplicate, split, audit -> reports/m1/
make train-baseline evaluate   # M2 baselines -> reports/m2/ (~5 min on CPU)
make train-encoder embed-baseline evaluate-encoder   # M3 -> reports/m3/ (~1 h on CPU)
make score-llm evaluate-llm   # M4 CPU models -> reports/m4/ (~1.5 h on CPU)
make score-veem evaluate-veem   # M4c: AT vs VEEM policy -> reports/m4c/ (~1 h on CPU)
make safeguard-notebook   # M4: rebuild the Kaggle GPU notebooks for gpt-oss-safeguard-20b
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
- **Labels are binary and tied to the platform.** TIDEs marks posts as transphobic or not, and the platform alone predicts that label well (ROC-AUC 0.854 without reading any text). In-distribution scores therefore partly reflect the platform, which is why every model is also evaluated on platforms it has never seen.
- **The graded outputs are not yet validated.** AT levels and VEEM stages are only checked for consistency with the binary labels; an owner-labelled golden set is in progress, with a single annotator so far.
- **Scope:** English text only, four platforms, 3,509 posts. Models are small enough for CPU (fine-tuning truncates posts to 256 tokens, the LLM classifiers to 512), and each policy uses one prompt without prompt tuning.
- **GPU results are single runs on a free Kaggle GPU.** Reasoning-model outputs vary with hardware and runtime, so the runtime version is pinned and run-to-run variation was measured (two identical runs differ on 1.8% of decisions); `make` on CPU does not reproduce these results.
- **The policies were written by the project author** on the basis of the thesis, not by a trust-and-safety team or by members of the affected communities.

## Author and AI assistance
**Tobias Scheffel.** The project builds on my MSc thesis (Universität Potsdam, 2024), which graded transphobic posts by radicalization state using the VEEM framework. I set the research direction (graded instead of binary detection, recent open datasets, evaluation that is honest about platform shortcuts and label noise), directed each milestone, and reviewed and approved every design decision and change before it was merged.

Implementation, analyses and documentation were developed with **AI assistance from Claude Code (Anthropic)**, working under my direction. Commits it helped write carry the trailer `Assisted-by: Claude Code (Anthropic)`. Every reported number comes from runs of the committed code and configs.

## License
Code: [MIT](LICENSE). Datasets keep their own terms; see [`docs/DATA.md`](docs/DATA.md).
