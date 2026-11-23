# Pull requests of the first repository (#1–#10)

The project started in a repository that was later replaced by this one (D-023). This file keeps the descriptions of its ten merged pull requests, unchanged except for headings and the closing AI-assistance line. Commit messages such as "Merge pull request #9" refer to the numbers below. Results quoted here are the state at the time of each merge; later corrections are recorded in `docs/decisions.md`.

| # | Title | Merged (UTC) | Branch |
|---|---|---|---|
| [1](#pr-1) | M0: Project scaffold | 2026-11-19 | `m0-scaffold` |
| [2](#pr-2) | Reframe project: graded anti-trans hate and radicalization detection | 2026-11-19 | `reframe-graded-hate` |
| [3](#pr-3) | chore: align project name with renamed repository | 2026-11-19 | `chore-rename-repo` |
| [4](#pr-4) | M1: Data download, deduplication, leakage audit and splits | 2026-11-19 | `m1-data` |
| [5](#pr-5) | M2: Baselines, full evaluation protocol, shortcut and label-shift analysis | 2026-11-19 | `m2-baselines` |
| [6](#pr-6) | docs: revise roadmap (M3–M9) — modern encoders, policy-following LLMs, RAG, multimodal | 2026-11-19 | `docs-roadmap-v2` |
| [7](#pr-7) | M3: Modern encoders — fine-tuned mmBERT-small vs frozen embeddings | 2026-11-19 | `m3-encoder` |
| [8](#pr-8) | M3b: seed variation and LP-FT; platform onboarding plan | 2026-11-20 | `m3b-seeds-lpft` |
| [9](#pr-9) | M4: policy-based LLM classifiers (Qwen3Guard, Qwen3-1.7B + policy, gpt-oss-safeguard-20b) | 2026-11-20 | `m4-policy-llm` |
| [10](#pr-10) | M4b: reasoning-effort pilot for gpt-oss-safeguard (pre-registered): no gain from medium effort | 2026-11-20 | `m4b-effort-pilot` |

---

<a id="pr-1"></a>
## #1: M0: Project scaffold
Merged 2026-11-19 from `m0-scaffold`.

### What changed
- **Instruction files:** `CLAUDE.md` and `docs/PROJECT_BRIEF.md` (project rules and full specification).
- **Packaging:** Python 3.12, `src/fraud_detection/` layout, `pyproject.toml` with exact pins (`pyyaml==6.0.3`, `pytest==9.2.0`, `ruff==0.17.5`) and a committed `uv.lock`.
- **Code:** `fraud_detection.config` with `load_config` (YAML, resolved against the project root) and `set_seed` (Python, NumPy and PyTorch if installed). Default config is `configs/default.yaml` (seed 42, data paths).
- **Tests:** 9 unit tests for config loading and seeding.
- **Makefile:** `setup`, `lint`, `format`, `test`, `check`, `clean`, `help`. `data` is a placeholder that exits with an error until M1.
- **CI:** `.github/workflows/ci.yml` runs `uv sync --locked`, `make lint` and `make test` on pushes to `main` and on pull requests.
- **Docs:** README skeleton (no results yet), `docs/decisions.md` (D-001 tooling, D-002 MIT license, D-003 reproducibility conventions), and `docs/DATA.md` (data card draft).
- **Other:** MIT `LICENSE`, plus `.gitignore` entries for `data/`, `models/`, `logs/` and `*.log`. Empty `dags/`, `notebooks/`, `reports/` and `scripts/` folders with `.gitkeep`.

### How to run
```bash
make setup   # needs uv
make check   # ruff + pytest, same as CI
```

### Results
No models yet. Local run on a fresh `.venv`: `ruff check` passes, `ruff format --check` passes, **9 passed** in pytest, and `uv build` produces a wheel. CI should run on this PR; please check that the **CI** check is green.

### Open questions
1. **License:** I chose MIT (see D-002). Change it if you prefer something else.
2. **Data card:** `docs/DATA.md` uses web-search facts that are marked as unverified. M1 replaces them with counts, sizes and SHA-256 checksums measured on the downloaded files.
3. **Network for M1:** this cloud environment currently blocks `kaggle.com` and `huggingface.co`, so M1's download needs them on the allowlist. A Kaggle API token may also be needed; I'll confirm that once the host is reachable.

---

<a id="pr-2"></a>
## #2: Reframe project: graded anti-trans hate and radicalization detection
Merged 2026-11-19 from `reframe-graded-hate`.

### What changed
The project moves from fraudulent job postings (EMSCAD, 2017) to **graded detection of anti-trans hate and online radicalization** on datasets from 2025 or later. The reasoning is recorded in `docs/decisions.md` (D-004).

- **`docs/PROJECT_BRIEF.md`** (rewritten)
  - New problem framing and guiding questions.
  - Evaluation protocol now covers a leakage audit, leave-one-platform-out splits and ordinal metrics for the graded task (macro-F1, quadratic weighted kappa, MAE).
  - Milestones M1–M7 adapted. M6 drift monitoring now uses a real shift: the held-out platform.
- **`CLAUDE.md`**
  - Project description and package name updated.
  - New rules: respect dataset terms (no redistribution, synthetic text in tests), optional datasets must never be required, harmful text is never quoted verbatim, no user-level features.
- **`docs/DATA.md`** (rewritten)
  - **TIDEs**: revision, size and SHA-256, all measured. Also measured: label counts, platform and post-type counts, and the label share per platform.
  - **Counter**: CC BY-NC-SA 4.0 per the repository README; full data only via a signed request form.
  - **HateDay**: gated access, no sharing allowed, no license stated.
  - Rejected datasets, each with the reason.
- **`README.md`**: new framing, data table and a content warning. The CI badge points to the new repo name.
- **Package rename**: `src/fraud_detection` → `src/hate_detection`, project name `graded-hate-detection`, `uv.lock` regenerated.

### Key data finding (measured)
In TIDEs the label depends strongly on the platform. Share labeled transphobic:

| Platform | Transphobic |
|---|---|
| Truth Social | 86% (839 / 974) |
| Tumblr | 53% (466 / 876) |
| YouTube | 19% (135 / 727) |
| Reddit | 6% (59 / 932) |

A model could learn platform style instead of transphobia. That's why the brief adds leave-one-platform-out evaluation and keeps metadata out of the features.

### How to run
```bash
make setup
make check
```

### Results
No models yet. Locally: ruff check passes, ruff format passes, **9 passed** in pytest.

### Open questions / actions for the owner
1. **Rename the repository** to `graded-hate-detection` (Settings → General → Repository name) **before merging**. GitHub keeps redirects from the old name. The README badge already uses the new name.
2. **Counter access:** request it via the form in the dataset's GitLab README. The project runs without it.
3. **Thesis mention:** the brief, README and D-004 name your MSc thesis (University of Potsdam, 2024). Remove those mentions if you prefer not to make that public.

---

<a id="pr-3"></a>
## #3: chore: align project name with renamed repository
Merged 2026-11-19 from `chore-rename-repo`.

### What changed
The repository was renamed to `anti-trans-hate-detection`. This PR updates every remaining mention of `graded-hate-detection`:
- `README.md`: title and CI badge (the badge was broken before this change)
- `CLAUDE.md`
- `docs/PROJECT_BRIEF.md`: title
- `pyproject.toml` (project name) and `uv.lock`
- `docs/decisions.md` (D-004): now also explains why the Python package stays `hate_detection`. The graded radicalization track (Counter) isn't limited to anti-trans content.

### How to run
```bash
make setup && make check
```

### Results
No models. Locally: ruff passes, **9 passed** in pytest.

### Open questions
None.

---

<a id="pr-4"></a>
## #4: M1: Data download, deduplication, leakage audit and splits
Merged 2026-11-19 from `m1-data`.

### What changed
**Pipeline (`make audit` runs it all, ~25 s on CPU)**
- `make data`: `scripts/download_data.py` downloads TIDEs from a **pinned Hugging Face revision** and verifies the **SHA-256** checksum. The file is written to a temp file first and only moved into place after the check passes.
- `make prepare`: `scripts/prepare_data.py` normalizes texts and clusters exact and near-duplicates (character 3–5-gram TF-IDF, cosine ≥ 0.8, union-find). It then builds:
  - a grouped, stratified 70/15/15 split (`StratifiedGroupKFold`, groups = duplicate clusters, strata = platform × label)
  - 4 leave-one-platform-out (LOPO) splits

  Split IDs go to `data/splits/` (git-ignored).
- `make audit`: `scripts/audit_data.py` writes the EDA and leakage audit to `reports/m1/`: `REPORT.md`, JSON files and 2 figures. These contain aggregate numbers only and **no post text**.

**Library (`src/hate_detection/`)**: `io.py` (download and checksum), `data.py` (TIDEs → common schema), `dedup.py`, `splits.py`, `leakage.py` (Cramér's V, label rates, metadata-only cross-validated scores).

**Tests:** 25 new unit tests (34 in total), all on synthetic text. They cover checksum failure handling, transitive duplicate clustering, no group crossing splits, LOPO purging, and leakage detection on a synthetic leaking column.

**Docs:** `DATA.md` (measured known issues), `decisions.md` D-005 (dedup method and threshold) and D-006 (split design and metadata handling), README and brief status.

**Dependencies:** `pandas==3.1.1`, `numpy==2.5.5`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`.

### How to run
```bash
make setup
make audit   # -> reports/m1/REPORT.md
make check
```

### Results (from `make audit`, seed 42)
**Leakage: the label can be predicted without reading the text.** Grouped 5-fold CV, logistic regression. The positive rate is 0.427, which is the PR-AUC of a random scorer.

| Features | ROC-AUC | PR-AUC |
|---|---|---|
| platform | 0.854 | 0.779 |
| post type | 0.723 | 0.582 |
| community | 0.872 | 0.784 |
| platform + post type + community | 0.878 | 0.797 |
| text length only | 0.543 | 0.471 |

- **Label share per platform:** Truth Social 86.1%, Tumblr 53.2%, YouTube 18.6%, Reddit 6.3%. All 727 "Video Comment" items come from YouTube.
- **Duplicates:** 21 exact pairs. With near-duplicates there are 59 clusters covering 161 items, mostly the same headline reposted. **8 clusters contain conflicting labels**, which is direct evidence of label noise for M5.
- **Splits:** 0 groups cross any split. The random split has 2,458 / 526 / 525 items (train / val / test) with a 42.7% / 43.0% transphobic share in train / test. LOPO test sets differ sharply from their training sets, e.g. Reddit 6.3% vs 55.9%: prior shift.
- **Reproducibility:** I deleted `data/` and re-ran `make audit`; all JSON outputs and figures were byte-identical.

### Decisions to review
- **Near-duplicate threshold 0.8 instead of 0.9.** By manual inspection, pairs between 0.8 and 0.9 are the same headline with a prefix or tracking link added (D-005).
- **Text-only models.** Metadata is used for auditing only. From M2 on, a metadata-only baseline is reported next to every model (D-006).

### Open questions
- `reports/m1/eda.json` lists community names that have ≥ 30 items (public subreddit and tag names, no users). OK to keep public?

---

<a id="pr-5"></a>
## #5: M2: Baselines, full evaluation protocol, shortcut and label-shift analysis
Merged 2026-11-19 from `m2-baselines`.

### What changed
**Models** (`src/hate_detection/models.py`): all share one interface (`fit` / `score`), and all except the reference model read **text only**.
- **Trivial:** predicts the training prior for every item.
- **Metadata only:** platform plus post type. Reference only, never deployable.
- **Two lexicons:** a project-curated anti-trans list (51 terms, `configs/lexicons/`) and HurtLex EN 1.2 (conservative level, downloaded with a checksum, CC BY-NC-SA 4.0).
- **TF-IDF + LogReg:** word 1–2-grams plus char 3–5-grams; C tuned on validation PR-AUC.
- **TF-IDF + LogReg, platform-reweighted:** the same model trained with platform-balanced sample weights.

**Evaluation** (`metrics.py`, `label_shift.py`, `scripts/evaluate.py`), on the random split and **all 4 leave-one-platform-out (LOPO) rotations**:
- PR-AUC and ROC-AUC with 1,000-resample bootstrap CIs.
- Recall at 1% / 5% FPR (threshold-free).
- Operating point with the threshold chosen on validation (FPR ≤ 5%).
- Tie-aware precision@k.
- Platt calibration, Brier score, ECE and a reliability diagram.
- **Paired bootstrap** model comparisons.
- Mean and **worst** platform across the LOPO rotations.

**Additions beyond plain baselines**
1. **Shortcut mitigation:** platform-balanced reweighting, plus a per-platform FPR check showing whether non-transphobic items are flagged more on some platforms.
2. **Label shift:** the EM method of Saerens et al. (2002) estimates an unseen platform's positive rate without labels, compared against naive estimates.
3. **Fairness slice:** false-positive rate on 7 trans-community subreddits, with Wilson CIs.
4. **Manual error analysis** of 25 false positives and 25 false negatives, categorized without quoting (`reports/m2/ERROR_ANALYSIS.md`).

**Tests:** 53 in total (19 new), all on synthetic text.
**Docs:** D-007 to D-011 in `docs/decisions.md`, a HurtLex entry in `DATA.md`, and a README results table.

### How to run
```bash
make setup
make train-baseline evaluate   # ~5 min on CPU -> reports/m2/REPORT.md
make check
```

### Results (seed 42; full tables in `reports/m2/REPORT.md`)
| Model | PR-AUC in-distribution | ROC-AUC in-distribution | ROC-AUC unseen platform (mean / worst) |
|---|---|---|---|
| Trivial | 0.430 | 0.500 | 0.500 / 0.500 |
| Metadata only (reference) | 0.771 [0.718, 0.819] | 0.859 | 0.472 / 0.389 |
| Lexicon curated | 0.491 [0.439, 0.537] | 0.558 | 0.538 / 0.525 |
| Lexicon HurtLex | 0.485 [0.428, 0.544] | 0.546 | 0.594 / 0.548 |
| **TF-IDF + LogReg** | **0.859** [0.813, 0.899] | **0.890** | **0.702** / 0.641 |
| TF-IDF + LogReg reweighted | 0.832 [0.779, 0.874] | 0.865 | 0.684 / 0.642 |

- **Text adds signal beyond the platform:** +0.088 PR-AUC over the metadata-only model (paired CI [+0.044, +0.129]).
- **Large generalization gap:** ROC-AUC falls from 0.890 to 0.702 on unseen platforms, and recall at 5% FPR falls from 0.549 to 0.165 (mean).
- **Reweighting** is worse in-distribution (−0.027, CI [−0.044, −0.012]) and doesn't help on unseen platforms. It only moves false positives between platforms: Truth Social 40% → 30%, Reddit 0.8% → 6.2%.
- **Label-shift EM fails:** it collapses to 0% or 100% on 3 of 4 held-out platforms, because the platforms differ in language and not only in base rate (D-011).
- **Fairness slice:** no over-flagging of trans community spaces compared with other Reddit communities (TF-IDF slice FPR 1.9% [0.9%, 3.6%] when Reddit is unseen).
- **Error analysis:**
  - 11 of the 25 false negatives contain no visible anti-trans content. Their labels likely describe the source community, which is input for M5.
  - False positives are driven by trans-topic news and by counter-speech.

**Reproducibility:** I deleted `data/` and ran `make audit train-baseline evaluate` from scratch. All metric and report files were byte-identical, and only the timing values in `training.json` changed.

### Open questions
1. **Curated lexicon:** it's project-written and not validated by the community, and `glaad.org` is blocked in the cloud environment. Should I cross-check it against GLAAD's list if you allow that host?
2. **ERROR_ANALYSIS.md** is a single-reviewer (AI) qualitative pass. Would you like to review a few items yourself? The candidates are in `data/analysis/` after `make evaluate`.

---

<a id="pr-6"></a>
## #6: docs: revise roadmap (M3–M9) — modern encoders, policy-following LLMs, RAG, multimodal
Merged 2026-11-19 from `docs-roadmap-v2`.

> **Merge PR #5 (M2) first.** This branch is built on top of it, so until #5 is merged the diff here also shows the M2 commits. Only the last commit belongs to this PR.

### What changed
Docs only (approved roadmap):
- **`docs/PROJECT_BRIEF.md`:** milestones M3–M9 rewritten.
  - **M3:** modern encoder (mmBERT-small) fine-tuned on CPU, plus an embedding baseline.
  - **M4:** policy-following LLM safety classifiers with a written, graded anti-trans policy (VEEM-inspired levels): Qwen3Guard-0.6B on CPU, gpt-oss-safeguard-20b in a Kaggle GPU notebook.
  - **M5:** RAG that retrieves policy sections and similar labeled examples.
  - **M6:** label noise and annotator disagreement.
  - **M7:** production lifecycle with a cost-aware cascade and a robustness check.
  - **M8:** multimodal (optional).
  - **M9:** documentation.
  - New non-goal: GPU results come from optional notebooks, are labeled as such, and always have a CPU-reproducible counterpart.
- **`CLAUDE.md`:** rule for GPU notebooks (self-contained, metrics saved as JSON, labeled as not reproducible with `make`).
- **`docs/DATA.md`:** multimodal candidates and their access and license status (MARSHAL, LT-EDI 2026, PrideMM, HateClipSeg, SynHate, MuTox).
- **`docs/decisions.md`:** D-012 records the roadmap change and its rationale. D-011 now references M7.
- **`README.md`:** milestone table updated. **`reports/m2/ERROR_ANALYSIS.md`:** milestone references updated.

### How to run
No code changes. `make check` passes (53 tests).

### Open questions / actions for the owner
1. **Kaggle account:** needed for the GPU notebooks and to check MARSHAL.
2. **MARSHAL** (Kaggle) and **LT-EDI 2026 memes** (Codabench): please check their license and terms, and whether the files contain media or only links. Both sites are unreachable from the cloud environment.

---

<a id="pr-7"></a>
## #7: M3: Modern encoders — fine-tuned mmBERT-small vs frozen embeddings
Merged 2026-11-19 from `m3-encoder`.

### What changed
**Models (all CPU)**
- **mmBERT-small fine-tuned** (2025, MIT): explicit PyTorch training loop in `src/hate_detection/encoder.py`.
  - Inputs: length-bucketed batches, max 256 tokens.
  - Loss: class-weighted cross-entropy.
  - Optimization: AdamW with warm-up and linear decay, gradient clipping, frozen token embeddings.
  - Early stopping on validation PR-AUC.
- **Frozen embeddings + LogReg:** mmBERT-small (mean-pooled), so the effect of fine-tuning is isolated, and **Qwen3-Embedding-0.6B** (2025, Apache-2.0; last-token pooling with a task instruction, as its model card recommends).

**Evaluation**
- `scripts/evaluate.py` is now config-driven. The M2 report regenerates **byte-identically**.
- New, reproducible **error-overlap** section: do the new models fix the M2 baseline's worst errors?

**Setup**
- CPU-only `torch==2.15.0` (from the PyTorch CPU index, no CUDA libraries) and `transformers==5.23.0`.
- The lockfile is limited to Linux x86_64 and macOS arm64.
- I added `download.pytorch.org` and `download-r2.pytorch.org` to the cloud environment's allowed hosts.

**Tests:** 58 in total. 5 new encoder tests use a tiny randomly initialized BERT, so they need no download.
**Docs:** D-013 (training loop), D-014 (frozen baselines), D-015 (results); README results table; MARSHAL findings in `DATA.md`.

### How to run
```bash
make train-baseline                         # M2 predictions are reused as references
make train-encoder embed-baseline           # ~45 min + ~6 min on 4 CPU cores
make evaluate-encoder                       # -> reports/m3/REPORT.md
```

### Results (seed 42; details in `reports/m3/REPORT.md`)
| Model | PR-AUC in-distribution | ROC-AUC in-distribution | ROC-AUC unseen platform (mean / worst) |
|---|---|---|---|
| TF-IDF + LogReg (M2) | 0.859 [0.813, 0.899] | 0.890 | 0.702 / 0.641 |
| mmBERT-small frozen + LogReg | 0.799 [0.741, 0.854] | 0.867 | 0.703 / 0.616 |
| Qwen3-Embedding-0.6B + LogReg | 0.863 [0.819, 0.901] | 0.896 | **0.750** / 0.625 |
| mmBERT-small fine-tuned | **0.877** [0.833, 0.915] | **0.905** | 0.663 / 0.583 |

- **In-distribution:** fine-tuning is best but **not significantly better than TF-IDF** (+0.018, paired CI [−0.019, +0.055]). It is significantly better than the same backbone frozen (+0.078).
- **Unseen platforms:** the fine-tuned model is the weakest text model, and the frozen Qwen3 embeddings are the strongest (Reddit: +0.154 PR-AUC over TF-IDF, CI [+0.047, +0.253]). This matches the "fine-tuning distorts pretrained features" effect (Kumar et al., 2022).
- **Thresholds don't transfer** for the fine-tuned model: a validation target of 5% FPR gives 41% FPR on unseen Truth Social and 31% on unseen Tumblr.
- **Hard cases stay hard:** of TF-IDF's 25 worst misses, no model catches more than 1.
- **Trans-community slice** (Reddit unseen): fine-tuned mmBERT flags 3.0% of slice posts vs 1.4% of other Reddit posts. The confidence intervals overlap, so this is something to monitor, not proof of bias.
- **Runtime and reproducibility:** 6–11 min per fine-tuning run. Retraining from scratch gave byte-identical scores, and so did recomputing the embeddings.

### Open questions
1. The **fine-tuning hyperparameters** are one standard setting, not tuned, to stay within the CPU budget. Should LP-FT (linear probe, then fine-tune) or a tuning sweep go into an optional Kaggle GPU notebook later?
2. For M7's production cascade, the frozen Qwen3 model looks like the safer default for new platforms. OK to plan with that?

---

<a id="pr-8"></a>
## #8: M3b: seed variation and LP-FT; platform onboarding plan
Merged 2026-11-20 from `m3b-seeds-lpft`.

### What changed
- **LP-FT** (`src/hate_detection/encoder.py`):
  - First trains only ModernBERT's classification head on frozen, mean-pooled features: Adam, full batch, best step by validation PR-AUC.
  - Then fine-tunes everything exactly as in M3. Only the starting point differs.
  - A test with a tiny ModernBERT checks that the probe stage leaves the encoder untouched.
- **Several seeds:** `scripts/train_encoder.py` now takes variants (`mmbert_ft`, `mmbert_lpft`) × seeds (42, 43, 44) and supports `--skip-existing`, so interrupted runs resume. The base seed reproduces the M3 predictions byte-identically.
- **Evaluation:** new seed summary in section 7 (mean, min, max) and LP-FT comparisons.
- **Docs:**
  - D-016 covers the method and results.
  - An **addendum to D-015** corrects two M3 claims that depended on a single seed.
  - D-017 adds the **platform onboarding process**, and the brief's M7 now includes the audit-sample experiment.
  - README updated.

### How to run
```bash
make train-encoder        # all variants and seeds, ~3.5 h on 4 CPU cores
make evaluate-encoder     # -> reports/m3/REPORT.md
```

### Results (3 seeds each; `reports/m3/REPORT.md`, section 7)
| Model | PR-AUC in-distribution | ROC-AUC unseen platform (mean) | ROC-AUC unseen platform (worst) |
|---|---|---|---|
| mmBERT fine-tuned | 0.870 [0.867, 0.877] | 0.686 [0.663, 0.702] | 0.618 [0.583, 0.640] |
| mmBERT LP-FT | 0.876 [0.866, 0.881] | 0.681 [0.667, 0.691] | 0.621 [0.576, 0.647] |
| TF-IDF + LogReg (M2) | 0.859 | 0.702 | 0.641 |
| Qwen3-Embedding + LogReg | 0.863 | **0.750** | 0.625 |

- **Seed noise is as large as many model differences.** Seed 42 was fine-tuning's worst seed on unseen platforms.
- **Corrected:** fine-tuning is *on par with* TF-IDF on unseen platforms across seeds, not "the weakest". The trans-community slice gap from M3 is within seed noise (1.2–3.0% FPR across seeds).
- **Holds:** frozen Qwen3 embeddings generalize best, above every fine-tuned and LP-FT run.
- **LP-FT gives no consistent gain:** significantly better on Truth Social (+0.053 PR-AUC), significantly worse on YouTube (−0.109), not significant elsewhere. Untested levers: a smaller learning rate in the fine-tuning stage, and more data per platform.

### Notes
- The training ran in batches: two container restarts and the 2-hour limit for background jobs stopped it, and it resumed via `--skip-existing`. The `chore:` commits only record training-log progress.

### Open questions
None. The next step is M4 (separate branch `m4-policy-llm`, already in progress).

---

<a id="pr-9"></a>
## #9: M4: policy-based LLM classifiers (Qwen3Guard, Qwen3-1.7B + policy, gpt-oss-safeguard-20b)
Merged 2026-11-20 from `m4-policy-llm`.

### What changed
- **Written, graded policy** `configs/policies/anti_trans_hate_v1.md`: levels AT0–AT3, inspired by the VEEM states, with decision rules and the output format `Level: N` (D-018).
- **CPU scoring of LLM classifiers** (`src/hate_detection/llm.py`, `scripts/score_llm.py`):
  - Scores come from answer-token log-probabilities in one forward pass, with no text generation.
  - The policy prefix's key/value cache is computed once and reused for every post.
  - The binary score is the **log-odds** P(level ≥ 1) vs P(level 0) (D-019).
- **Models**
  - Qwen3Guard-Gen-0.6B, a generic guard with a fixed built-in policy (CPU).
  - Qwen3-1.7B reading our policy (CPU).
  - gpt-oss-safeguard-20b reading our policy, run in a **Kaggle GPU notebook** (`notebooks/m4_gpt_oss_safeguard_kaggle.ipynb`, generated by `scripts/build_safeguard_notebook.py`). The notebook stores only item IDs, levels and timings: no post text and no model reasoning.
  - `scripts/import_safeguard.py` turns the notebook's levels into predictions.
- **Evaluation** (`scripts/evaluate.py`, `configs/m4.yaml`)
  - Same protocol as M2/M3.
  - New section 7 compares graded levels with the binary labels (`metrics.graded_level_table`, unit-tested).
  - Optional models (the GPU result) are skipped when their predictions are missing, so `make evaluate-llm` runs on CPU alone.
  - The M2 and M3 reports still regenerate byte-identically.
- **Docs**
  - D-018 (policy), D-019 (scoring method, including the log-odds correction below) and D-020 (results).
  - README M4 results, and an M4 status note in the brief.
- **Merged `main`** (PR #8, M3b) into this branch: the decision log is ordered D-016–D-020, and the report script keeps both the seed-variation and graded-level sections. All reports regenerate unchanged.

### How to run
```bash
make score-llm evaluate-llm      # CPU models -> reports/m4/ (~80 min scoring on 4 threads)
make safeguard-notebook          # rebuild the Kaggle notebook from the policy
## Kaggle: GPU T4 x2, Internet on, LIMIT = None, Save & Run All; download the levels CSV, then
uv run python scripts/import_safeguard.py gpt_oss_safeguard_20b_levels.csv
make evaluate-llm
```

### Results
All numbers are from `reports/m4/REPORT.md`. The gpt-oss-safeguard rows are **GPU-notebook results**, which `make` on CPU does not reproduce.

| Model | Test PR-AUC | Operating point: test recall / FPR | Unseen platform ROC-AUC, mean / worst | Unseen platform recall @5% FPR | Time per post |
|---|---|---|---|---|---|
| TF-IDF + LogReg (trained) | 0.859 | 0.527 / 0.037 | 0.702 / 0.641 | 0.165 | – |
| mmBERT-small fine-tuned, seed 42 (trained) | 0.877 | 0.580 / 0.057 | 0.663 / 0.583 | 0.133 | – |
| Qwen3Guard-0.6B, built-in policy | 0.706 | 0.226 / 0.064 | 0.745 / 0.579 | 0.166 | 0.51 s CPU |
| Qwen3-1.7B + our policy | 0.767 | 0.257 / 0.030 | **0.765** / 0.611 | 0.244 | 0.84 s CPU |
| gpt-oss-safeguard-20b + our policy | 0.703 | **0.584 / 0.054** | 0.713 / **0.644** | **0.326** | 4.4 s per T4 |

**Main findings (details in D-020):**
- **Same platforms:** trained models rank best.
- **Unseen platforms:** the zero-shot policy models do at least as well as anything trained on TIDEs, because they cannot learn the platform shortcut.
- **gpt-oss-safeguard is a decision rule, not a ranker.** It outputs one of 4 levels, so PR-AUC and ROC-AUC understate it.
  - At "level ≥ 1" it matches fine-tuned mmBERT's operating point (precision 0.89) without any training.
  - It catches 10 of the 25 transphobic posts that TF-IDF ranked lowest. The next best model catches 4.
- **Its graded levels track the labels:** 24% of AT0 posts are labelled transphobic, versus 88%, 95% and 90% at AT1–AT3. It is stricter than the TIDEs annotators: it flags 28% of posts, while 43% are labelled transphobic.
- **Our policy beats the generic guard:** +0.062 PR-AUC, CI [+0.006, +0.113]. Model size also differs (1.7B vs 0.6B), so this is not a clean ablation.
- **Over-enforcement signal:** gpt-oss-safeguard flags 4 of 63 non-hateful posts from trans-community subreddits. The slice is small; this goes into the M6 audit.

**Correction during the milestone:**
- The first CPU run scored posts by P(level ≥ 1), stored rounded.
- Qwen3-1.7B is so confident that 1,303 posts got exactly 1.0. Recall at 5% FPR therefore came out as 0, and the validation-chosen threshold flagged nothing.
- Switching to log-odds removed all ties, and the re-run reproduced the probabilities to within 1e-6 (D-019).

### Open questions (resolved)
1. ~~Is a medium reasoning-effort run worth it?~~ **Answered by the pre-registered pilot in #10 (D-021).** Medium effort gives no gain: balanced accuracy −0.001, CI [−0.020, +0.018], at 3.7× the GPU time. Low effort stays the reference for M5 and M6.
2. ~~Graded labels: how should the AT0–AT3 levels be validated?~~ **Decided:**
   - **C:** compare the policy's sub-codes with the owner's thesis categories and release v2 if needed.
   - **A:** build an owner-labelled golden set (IDs and levels only) at the start of M6.
   - **B:** the owner requests Counter access in parallel.

---

<a id="pr-10"></a>
## #10: M4b: reasoning-effort pilot for gpt-oss-safeguard (pre-registered): no gain from medium effort
Merged 2026-11-20 from `m4b-effort-pilot`.

Follow-up to #9 (merged): now targets `main`.

### What changed
- **Pre-registered pilot (D-021).** The design and decision rule were written down before the run. Later amendments were also made before any results existed: failed requests, diagnostics, and the context window.
  - 500 items sampled at random from the random split's **train and validation** items. Test items are excluded, so choosing a setting doesn't look at the test set.
  - Each item is scored at **medium** effort and again at **low** effort. The second low run, compared with the M4 full run, measures run-to-run variation.
  - Rule: adopt medium for M5/M6 only if its balanced-accuracy gain over the low repeat has a 95% CI above 0 **and** is larger than the run-to-run change.
- **Kaggle notebook** `notebooks/m4b_gpt_oss_safeguard_effort_pilot_kaggle.ipynb`, generated by `scripts/build_safeguard_notebook.py`. It embeds only item IDs and stores no text and no reasoning.
  - Each request has a 600 s time limit. A failed request is recorded and the run continues, and the stop button works.
  - Diagnostics: why generation stopped, tokens generated, and answer length.
  - Context window of 8,192 tokens. The Ollama log of the format check showed a 4,096-token default on a T4 that cut off long medium-effort reasoning.
  - The full-run notebook from #9 regenerates byte-identically.
- **Analysis** `scripts/analyze_effort_pilot.py` → `reports/m4/EFFORT_PILOT.md` and `effort_pilot.json`.
  - New tested metrics: `balanced_accuracy`, `paired_decision_comparison` (paired bootstrap + exact McNemar) and `ordinal_agreement` (quadratic weighted kappa).
- **Run info committed:** two 5-item format checks and the 500-item run. All are GPU-notebook results.
- **Docs:** D-021 (design, amendments, results) and one README line.

### How to run
```bash
make safeguard-notebook   # builds both Kaggle notebooks (the pilot needs data/splits from make audit)
## Kaggle: GPU T4 x2, Internet on, PILOT_N = 500, Save & Run All; download the two levels CSVs and run_info_pilot.json
uv run python scripts/analyze_effort_pilot.py safeguard_pilot_medium_levels.csv safeguard_pilot_low_levels.csv run_info_pilot.json
```

### Results
Kaggle, 2 × T4, Ollama 0.40.16. **GPU-notebook result**, not reproduced by `make` on CPU. No request failed.

| Run | Recall | FPR | Balanced accuracy |
|---|---|---|---|
| low (M4 full run) | 0.591 | 0.073 | 0.759 |
| low (repeat) | 0.573 | 0.069 | 0.752 |
| medium | 0.560 | 0.058 | 0.751 |

- **Effort effect (medium − low repeat):** balanced accuracy −0.001, 95% CI [−0.020, +0.018], McNemar p = 1.0.
- **Run-to-run variation:** −0.007, CI [−0.020, +0.006].
- **Decision: keep low effort for M5 and M6.** On this sample, any gain from medium is at most about 2 points of balanced accuracy.
- Medium changes 4.4% of decisions, while two low runs differ on 1.8%. Levels also agree less (kappa 0.871 vs 0.954).
- **Cost:** medium takes **3.7× the GPU time** (3,672 s vs 999 s wall clock for 500 items). Median tokens generated: 167 vs 76.
- **Runaway reasoning:** 3 of 500 medium answers (0.6%) were cut off even at 8,192 tokens. Excluding them changes nothing. A production setup needs a token budget and a fallback.
- **Measurement note for M7:** per-item seconds include queueing behind another item on the same server. They are valid as GPU-seconds per item, not as request latency.

### Open questions
1. The pilot only measures agreement with TIDEs' binary labels. Whether medium effort improves the **levels themselves** can only be checked against graded labels: the owner golden set (step A) or Counter (step B).

---

Prepared with AI assistance (Claude Code).
