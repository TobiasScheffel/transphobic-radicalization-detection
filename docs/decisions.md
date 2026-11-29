# Design decisions

Each entry records the context, the options considered, the choice and the rationale. Newest entries go at the bottom.

---

## D-001: Tooling — uv, ruff, pytest, `src/` layout

**Context.** The project has to be reproducible from a fresh clone, in CI and in short-lived cloud sessions.

**Options.**
1. pip with `requirements.txt` pinned by hand.
2. Poetry.
3. uv with `pyproject.toml` and a committed `uv.lock`.

**Choice.** Option 3. Direct dependencies are pinned to exact versions in `pyproject.toml`, and `uv.lock` pins the full transitive tree with hashes. CI runs `uv sync --locked`, which fails if the lockfile is out of date instead of silently resolving new versions.

**Rationale.**
- A lockfile with hashes is what makes "same code, same environment" true; a hand-pinned requirements file usually pins only direct dependencies.
- uv is fast enough that CI setup takes seconds, and it can install the pinned Python version itself.
- ruff replaces flake8, isort and black with one fast tool and one config block.
- The `src/` layout forces tests to import the *installed* package rather than files that happen to sit next to them. This catches packaging mistakes early.

---

## D-002: Code license — MIT

**Context.** The repository is a public portfolio project. The brief asks the owner to choose a license.

**Options.** MIT, Apache-2.0, no license (all rights reserved).

**Choice.** MIT.

**Rationale.** It is short, widely understood and lets anyone read, run and reuse the code. Apache-2.0 adds an explicit patent grant, which matters little for a project of this kind. Without any license, others would technically not be allowed to reuse the code. The license covers the code only; the datasets keep their own licenses (see `docs/DATA.md`).

---

## D-003: Reproducibility conventions

**Context.** Every reported number must be reproducible from committed code and configs.

**Choice.**
- Settings live in `configs/*.yaml`; code reads them through `hate_detection.config.load_config`, which resolves paths relative to the project root.
- Every entry point calls `hate_detection.config.set_seed`, which seeds Python, NumPy and PyTorch (when installed). The default seed is 42.
- Metrics are written as JSON to `reports/`; data and model artifacts are never committed.

**Rationale.** Configs in files rather than command-line flags make a run fully described by a commit hash plus a config path. Seeding in one helper avoids forgetting one of the random number generators.

---

## D-004: Reframe from fraudulent listings to graded anti-trans hate and radicalization

**Context.** The first plan used EMSCAD (job-posting fraud, 2017) as a stand-in for harmful marketplace listings. The owner asked for recent datasets (2025 or later) that connect to their MSc thesis, which clustered transphobic posts on X into VEEM radicalization states (Baruch et al., 2018) and found low inter-annotator agreement.

**Options.**
1. Keep EMSCAD (old, unrelated to the thesis).
2. Collect new data from a platform API (labeling cost, platform terms, ethics review; out of scope).
3. Use recent, documented research datasets: TIDEs (transphobia, 2025), Counter (radicalization levels, 2025), HateDay (realistic prevalence, 2025).

**Choice.** Option 3, with TIDEs as the primary dataset because it is available without a request and its authors allow use in academic and non-academic projects. Counter and HateDay are optional because they need a signed form or gated access. Licensing evidence is recorded per dataset in `docs/DATA.md`.

**Rationale.**
- **Graded rather than binary.** Moderation decisions depend on severity. Counter's ordinal radicalization level and call-for-action flag map closely onto the three VEEM states and the thesis's call-for-violent-action dictionary.
- **A real distribution shift.** TIDEs covers four platforms with very different label rates. Leave-one-platform-out evaluation tests what happens when a model meets a platform it was not trained on, and gives the drift-monitoring milestone a real shift instead of a simulated one.
- **Honest about labels.** TIDEs was labeled by members of the targeted community; Counter documents annotator disagreement. Both support the label-noise milestone.
- **Project name.** The repository is renamed to `anti-trans-hate-detection` and the package to `hate_detection` to match the new scope. The package name stays broader because the graded radicalization track (Counter) is not limited to anti-trans content.

**Trade-offs.** TIDEs is small (3,509 items), so confidence intervals will be wide. The strongest graded data (Counter) may not become available; the brief keeps every milestone runnable without it.

**Reference.** Baruch, B., Ling, T., Warnes, R., & Hofman, J. (2018). Evaluation in an emerging field: Developing a measurement framework for the field of counter-violent-extremism. *Evaluation, 24*(4), 475–495. https://doi.org/10.1177/1356389018803218

---

## D-005: Near-duplicate detection with character n-grams and a 0.8 threshold

**Context.** If the same or almost the same text appears in training and test data, the test score measures memorization, not generalization. Social media data is full of reposts and lightly edited copies.

**Options.**
1. Exact matching only (misses edits such as an added "BREAKING" or a tracking link).
2. MinHash / locality-sensitive hashing (scales to millions of items, but approximate and an extra dependency).
3. Exact cosine similarity of character 3–5-gram TF-IDF vectors, then union-find clustering.

**Choice.** Option 3 at a cosine threshold of 0.8. Texts are normalized first (lowercase, URLs and @mentions removed, punctuation collapsed).

**Rationale.**
- With 3,509 items, an exact pairwise comparison takes seconds, so an approximation is unnecessary. At millions of items, MinHash-LSH would be the right tool.
- Character n-grams are robust to small edits, typos and tokenization differences, which word-level features miss.
- **Union-find** turns pairs into clusters transitively: if A≈B and B≈C, all three share one group even when A and C are less similar.
- **Threshold.** Manual inspection showed that pairs between 0.8 and 0.9 are the same headline with a prefix, suffix or tracking link added, so 0.9 would leave copies on both sides of a split. Over-grouping only costs a little split flexibility, while under-grouping leaks test data. The sensitivity table in `reports/m1/REPORT.md` shows how cluster counts change from 0.7 to 0.95.

---

## D-006: Split design and handling of leaking metadata

**Context.** The M1 audit showed that platform alone predicts the label with ROC-AUC 0.854, community with 0.872 and post type with 0.723 (`reports/m1/leakage.json`).

**Options.**
1. Random split, metadata allowed as features (highest scores, but they would mostly measure platform recognition).
2. Random split, text only.
3. Text only, evaluated on both a grouped random split and leave-one-platform-out (LOPO) splits.

**Choice.** Option 3.
- **Grouped, stratified split (70/15/15).** `StratifiedGroupKFold` with 20 folds; groups are the duplicate clusters, strata are platform × label. Three folds become test and three validation.
- **LOPO splits.** One platform is the test set; the other three are split 85/15 into train and validation. Groups that also occur on the held-out platform would be excluded from training ("purged"); in TIDEs no cluster spans platforms, so nothing is excluded.
- **Features.** Models see only the text. Platform, post type and community are used for auditing and per-platform reporting, never as model inputs.
- **Reference baseline.** From M2 on, a metadata-only model is reported next to every text model, so that the gain from reading the text is visible.

**Rationale.**
- Stratifying on platform × label keeps each platform's label mix similar across splits; grouping guarantees that no duplicate cluster crosses a split (checked in tests and reported as "groups crossing splits = 0").
- LOPO answers the deployment question: what happens on a platform the model never saw? The label rate on the held-out platform differs sharply from training (e.g. 6.3% transphobic on Reddit vs 55.9% in its training set), so LOPO also tests robustness to **prior shift**, which matters for threshold choice and calibration.
- Using metadata as features would let a model learn "Truth Social ⇒ transphobic". That would fail on any new platform and penalize all content from communities with a high base rate, which is a fairness problem as well as a robustness one.

---

## D-007: Two keyword baselines — a curated anti-trans list and HurtLex

**Context.** A keyword baseline shows what simple term matching achieves, which is how many moderation systems start.

**Options.** (A) A small, transparent list written for this project; (B) an established general hate lexicon; (C) both.

**Choice.** Both. `configs/lexicons/anti_trans_terms.txt` (not published since D-025) holds 51 project-curated terms and phrases (slurs, dehumanizing and pathologizing framing, "groomer" framing, identity denial, framing of gender-affirming care as violence). Ambiguous words that are mostly harmless (e.g. "trap") are excluded. HurtLex English v1.2, conservative level (3,360 lemmas), is downloaded with a checksum at run time and not committed (CC BY-NC-SA 4.0; Bassignana et al., 2018).

**Honesty note.** The curated list is **not** taken from a published source and was not validated by trans community members. GLAAD publishes a list of terms to avoid, but we could not access it from the project environment, so we do not claim to follow it.

**Result (`reports/m2/REPORT.md`).** Both lexicons are weak: test PR-AUC 0.491 (curated) and 0.485 (HurtLex) against a positive rate of 0.430, and no significant difference between them on the random split. The curated list is very precise when it fires (FPR 1.3% at the operating point) but catches few items (recall 12.8%). Most transphobic posts contain no slur; the hostility lives in framing and context.

---

## D-008: Platform-balanced reweighting as a shortcut mitigation

**Context.** Platform alone predicts the label well (D-006). A model may partly learn "this reads like Truth Social" instead of transphobia.

**Method.** Each training item gets the weight N / (K · n_cell), where n_cell is the number of items with its (platform, label) combination and K the number of such cells. Under these weights every platform has a 50% positive rate and the same total weight, so platform no longer helps the training objective. Compared against the same TF-IDF model with ordinary class balancing.

**Result.**
- In distribution it is **worse**: PR-AUC −0.027 (paired bootstrap 95% CI [−0.044, −0.012]).
- On unseen platforms it does **not help**: mean ROC-AUC 0.684 vs 0.702, and no rotation improves significantly.
- It **does** narrow the platform gap among non-transphobic items: on the random test split, the false-positive rate on Truth Social drops from 40% to 30%, while Reddit rises from 0.8% to 6.2% (small samples; see report).

**Conclusion.** Reweighting changes *where* errors happen, not how many. The platforms differ in vocabulary and style (covariate shift), not only in base rate, so balancing the label mix cannot remove the shortcut. It stays in the pipeline as a reference; M3 will test whether models that read context generalize better.

---

## D-009: An evaluation slice for over-enforcement on trans community spaces

**Context.** A detector that flags trans people's own posts harms the community it is meant to protect. TIDEs records the source community, which lets us measure this without using it as a feature.

**Choice.** Slice = Reddit communities run by and for trans people (7 subreddits listed in `configs/m2.yaml`). We report the false-positive rate on non-transphobic slice items at the operating threshold, with Wilson 95% intervals, on the random split (n = 63 negatives) and on the Reddit-held-out split (n = 429 negatives), next to other Reddit communities and all negatives.

**Result.** No baseline over-flags the slice relative to other Reddit communities; the TF-IDF model's slice FPR is 1.9% [0.9%, 3.6%] when Reddit is unseen. HurtLex has the highest slice FPR among text models (3.0%). The slice is small, mostly support and medical-question posts, and does not cover reclaimed language well, so this is a first check, not a fairness guarantee.

---

## D-010: Evaluation mechanics

- **Threshold.** Chosen on validation as the lowest score threshold with validation FPR ≤ 5%, then applied unchanged to test ("operating point"). Ties at the threshold count as negative, so the target is never exceeded on validation.
- **Threshold-free comparison.** Recall at 1% / 5% FPR read off the test ROC curve; fair for comparing models, but not achievable without labels, so both are reported.
- **Calibration.** Platt scaling (a one-feature logistic regression on the score) fitted on validation; Brier score, expected calibration error (10 equal-width bins) and a reliability diagram on test.
- **Uncertainty.** Percentile bootstrap (1,000 resamples) for test metrics. Model comparisons use a **paired** bootstrap: both models are scored on the same resamples, which removes shared sampling noise and gives much tighter intervals for the difference than two separate CIs.
- **Precision@k with ties.** If the k-th place falls in a block of equal scores, the block contributes its average positive rate, so results do not depend on row order (relevant for constant and count-based scores).
- **Cross-platform summary.** ROC-AUC and recall@FPR do not depend on the positive rate, so they are averaged across the four leave-one-platform-out rotations together with the worst platform. PR-AUC is reported as lift over each platform's positive rate.

---

## D-011: Label-shift adjustment (EM) tested and rejected for now

**Context.** The share of transphobic items ranges from 6% (Reddit) to 86% (Truth Social). If label shift held, i.e. only the class mix changed while each class looked the same, the EM procedure of Saerens et al. (2002) could estimate a new platform's rate from unlabeled scores. That would give both a monitoring signal and better-calibrated probabilities.

**Method.** TF-IDF scores are Platt-scaled on validation, then EM re-estimates the held-out platform's positive rate. Compared against the naive mean probability and classify-and-count.

**Result.** EM collapses to the boundary on three of four platforms: 0% for Reddit (true 6.3%), 100% for Truth Social (true 86.1%), 0% for YouTube (true 18.6%), and 13% for Tumblr (true 53.2%). It moves in the right direction for Reddit and Truth Social, so Brier improves there, but it is worse than the naive estimate for Tumblr and YouTube.

**Why.** EM is reliable when posteriors are calibrated and the label-shift assumption holds (Alexandari et al., 2020). Here neither holds: the platforms differ in language, not just in class mix, and with a ROC-AUC of about 0.7 on unseen platforms the posteriors are too weak and miscalibrated. Small calibration errors then compound over EM iterations.

**Consequence.** We do not use EM-adjusted probabilities. For monitoring (M7) we will track score distributions (PSI) and a small labeled audit sample per platform instead, and revisit EM with better models (M3+) and bias-corrected calibration.

**References.**
Alexandari, A., Kundaje, A., & Shrikumar, A. (2020). Maximum likelihood with bias-corrected calibration is hard-to-beat at label shift adaptation. In *Proceedings of the 37th International Conference on Machine Learning (ICML 2020)*. https://arxiv.org/abs/1901.06852

Bassignana, E., Basile, V., & Patti, V. (2018). Hurtlex: A multilingual lexicon of words to hurt. In *Proceedings of the Fifth Italian Conference on Computational Linguistics (CLiC-it 2018)*.

Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41. https://doi.org/10.1162/089976602753284446

---

## D-012: Roadmap revision — modern encoders, policy-following LLMs, RAG, multimodal

**Context.** The original plan used an NLI-based zero-shot classifier (M4). By 2025–2026 this is no longer representative of practice. Safety teams now use open-weight models that classify content against a policy written by the platform, and research has moved to retrieval-augmented and multimodal moderation. The M2 error analysis also showed concrete gaps: implicit hostility, coded vocabulary and counter-speech.

**Choice.** M3 fine-tunes a modern encoder (mmBERT-small; Marone et al., 2025). M4 classifies against a written, graded anti-trans policy with Qwen3Guard-Gen-0.6B on CPU (Qwen Team, 2025) and gpt-oss-safeguard-20b on a free GPU (OpenAI, 2025). M5 adds retrieval of policy sections and similar labeled examples. M6 covers label noise and M7 the production lifecycle, now including a cost-aware cascade. M8 (multimodal) stays optional until a suitable dataset is accessible. M9 is documentation.

**Rationale.**
- **Policy-following models** separate *what the rules are* (a document the platform edits) from *how they are applied* (the model). That is how policy changes ship without retraining, and the graded levels connect directly to the VEEM-based thesis work.
- **Retrieval** targets the failure modes measured in M2 instead of adding capacity blindly.
- **Cascade** reflects real cost constraints: an LLM call per item is far more expensive than a linear model, so it is reserved for uncertain cases.
- **Compute.** The cloud environment has no GPU. GPU-only models run in notebooks on Kaggle's free tier, which documents a weekly GPU quota, unlike Colab. Their results are labeled as notebook results, and every headline result keeps a CPU-reproducible counterpart.

**References.**
Marone, M., et al. (2025). *mmBERT: A modern multilingual encoder with annealed language learning*. arXiv. https://arxiv.org/abs/2509.06888

OpenAI. (2025, October 29). *gpt-oss-safeguard technical report*. https://openai.com/index/gpt-oss-safeguard-technical-report

Qwen Team. (2025). *Qwen3Guard technical report*. arXiv. https://arxiv.org/abs/2510.14276

---

## D-013: Fine-tuning a modern encoder on CPU (mmBERT-small)

**Context.** M3 tests whether a transformer that reads words in context beats bag-of-n-grams, especially on unseen platforms. The cloud environment has 4 CPU cores and no GPU, and each run should take about 30 minutes or less.

**Options.** (1) Classic BERT-base / RoBERTa-base (2018–2019, 110–125M parameters); (2) DeBERTa-v3-base (strong but slow on CPU); (3) a 2025 encoder with the ModernBERT architecture: mmBERT-small (Marone et al., 2025; 140M parameters, of which 98M are the token-embedding matrix of its 256K-token multilingual vocabulary and 42M are the transformer layers; MIT license).

**Choice.** mmBERT-small, revision pinned in `configs/m3.yaml`.

**Training loop** (`src/hate_detection/encoder.py`, written out explicitly instead of using a trainer class):
- **Input.** Texts tokenized once, truncated at 256 tokens (covers 97.4% of TIDEs texts in full). Training batches of 16 group texts of similar length (shuffled length buckets), so little compute is spent on padding.
- **Loss weighting.** Cross-entropy with class weights n / (2 · n_class): errors on the rarer class cost more, which counters imbalance without resampling or changing the data.
- **Optimizer.** AdamW, learning rate 5e-5, weight decay 0.01, linear warm-up over the first 10% of steps and linear decay to zero, gradient clipping at norm 1.0. Warm-up avoids large, destabilizing updates while the new classification head is still random; clipping guards against occasional exploding gradients.
- **Frozen token embeddings.** The 98M-parameter embedding matrix is not updated. With ~2,500 English training texts, updating rows for a 256K multilingual vocabulary adds optimizer memory and time and risks over-fitting rare tokens, while the 42M transformer parameters and the head still adapt.
- **Early stopping.** After each epoch (at most 4) the model scores the validation set; the epoch with the best validation PR-AUC is kept, and training stops after one epoch without improvement. Validation data also chooses the threshold later, but never the test data.
- **Score.** logit(transphobic) − logit(not transphobic), so the same evaluation code (Platt calibration, thresholds) applies as for M2.
- **No hyperparameter search.** One standard configuration, to stay within the CPU budget; this is a limitation, and a GPU notebook could tune learning rate and epochs.

---

## D-014: Frozen-encoder baselines (embeddings + logistic regression)

**Context.** To tell whether fine-tuning helps, it must be compared with simply reusing a pretrained model's representation.

**Choice.** Two frozen encoders, each followed by a class-weighted logistic regression with C chosen on validation PR-AUC:
- **mmBERT-small, mean-pooled** — the same backbone as the fine-tuned model, so the difference isolates the effect of fine-tuning.
- **Qwen3-Embedding-0.6B, last-token pooled** (2025, Apache-2.0) — a dedicated embedding model, used with a one-sentence task instruction as its documentation recommends for classification. The instruction describes the task, not the labels.

Embeddings are computed once for all texts and cached in `data/embeddings/` (git-ignored).

**References (D-013, D-014).**
Marone, M., et al. (2025). *mmBERT: A modern multilingual encoder with annealed language learning*. arXiv. https://arxiv.org/abs/2509.06888

Qwen Team. (2025). *Qwen3-Embedding-0.6B* [Model card]. Hugging Face. https://huggingface.co/Qwen/Qwen3-Embedding-0.6B — recommends a one-sentence, task-specific instruction in the format `Instruct: {task}\nQuery:{text}` and reports typical gains of 1–5% from instructions.

---

## D-015: M3 results — fine-tuning wins in distribution, frozen embeddings generalize better

**Setup.** `make train-encoder embed-baseline evaluate-encoder`; full tables in `reports/m3/REPORT.md`. Fine-tuning took 6–11 minutes per split scheme on 4 CPU cores (best epoch 2–4; 2.65% of texts truncated at 256 tokens).

**Results.**
- **In distribution**, fine-tuned mmBERT-small has the highest PR-AUC (0.877 [0.833, 0.915]), but it is **not significantly better** than TF-IDF + LogReg (+0.018, paired CI [−0.019, +0.055]). Fine-tuning clearly beats the frozen version of the same backbone (+0.078, CI [+0.028, +0.123]).
- **On unseen platforms** the ranking flips. Fine-tuned mmBERT is the weakest text model (mean ROC-AUC 0.663, worst 0.583 on Truth Social), while frozen **Qwen3-Embedding-0.6B + LogReg generalizes best** (mean ROC-AUC 0.750). On Reddit, Qwen3 beats TF-IDF by +0.154 PR-AUC (CI [+0.047, +0.253]).
- **Thresholds do not transfer** for the fine-tuned model: a threshold set for 5% FPR on validation gives 41% FPR on Truth Social and 31% on Tumblr when those platforms are unseen.
- **Hard cases remain hard.** Of the 25 transphobic items TF-IDF scored lowest (reviewed by hand in M2), no model catches more than one. Of TF-IDF's 25 worst false positives, Qwen3 still flags 7 and fine-tuned mmBERT 11.
- **Trans community slice.** When Reddit is unseen, fine-tuned mmBERT flags 3.0% [1.8%, 5.1%] of non-transphobic posts in trans communities versus 1.4% [0.6%, 2.9%] in other Reddit communities. The intervals overlap, so this is a warning sign to monitor, not proof of bias. The frozen-embedding models have the lowest slice FPR (0.2% mmBERT, 0.5% Qwen3).

**Interpretation.** This matches a known effect: fine-tuning updates the lower layers and can distort general-purpose pretrained features, so it gains in distribution but loses under distribution shift, while a linear probe on frozen features keeps them (Kumar et al., 2022). With ~2,500 training texts dominated by platform-specific style, the fine-tuned model learns those styles. In the three runs that reached epoch 4, training loss fell to 0.03–0.07 while validation PR-AUC changed by at most 0.012 from epoch 3, a sign of memorization rather than further learning.

**Consequences.**
- For deployment on new surfaces, the frozen embedding model is the safer default; fine-tuning needs data from the target platform.
- Next steps that address the cause rather than adding capacity: linear-probe-then-fine-tune (LP-FT; Kumar et al., 2022) in a GPU notebook, policy-based classification (M4) and retrieval (M5) for implicit cases, and label review (M6) for items whose labels describe the community rather than the text.

**Reproducibility.** Retraining the random-split model from scratch produced byte-identical scores, and recomputing both embedding caches produced byte-identical baseline predictions (same machine type, CPU, fixed seeds).

**Limitations.** One training configuration without hyperparameter search, one seed. The frozen mmBERT probe chose the largest C in the grid (100) on 3 of 5 schemes; the gain from C = 10 to 100 on validation was small (at most +0.013 PR-AUC).

**Reference.**
Kumar, A., Raghunathan, A., Jones, R., Ma, T., & Liang, P. (2022). Fine-tuning can distort pretrained features and underperform out-of-distribution. In *International Conference on Learning Representations (ICLR 2022)*. https://arxiv.org/abs/2202.10054

---

## D-016: Seed variation and LP-FT (M3b)

**Context.** M3 compared single runs, so it could not separate real differences from luck of the random seed, and the fine-tuned model generalized worst to unseen platforms (D-015).

**Choice.**
- **Three seeds** (42, 43, 44) for every fine-tuned variant. The seed controls the random initialization of the classification head and the batch order; the data splits stay fixed. Frozen-embedding and TF-IDF models are deterministic given the split, so they need no seed runs.
- **LP-FT** (Kumar et al., 2022): first train only the classification head on frozen pooled features (Adam, learning rate 1e-3, full batch, best step by validation PR-AUC, at most 500 steps), then fine-tune the whole model exactly as in D-013. Only the starting point differs, so any difference is attributable to the probe stage.

**Why LP-FT should help.** At the start of ordinary fine-tuning the head is random, so its large and noisy gradients flow into the pretrained layers and reshape features that were useful beyond the training distribution. A head that already fits the frozen features produces small, informative gradients, so the pretrained features change less.

**No broad hyperparameter sweep.** With ~500 validation items, choosing among many configurations risks fitting the validation set; seeds and LP-FT answer the open questions more directly.

---

## D-017: Platform onboarding instead of a fixed default model

**Context.** Leave-one-platform-out evaluation (D-006) simulates content without labels. In deployment the platform is always known: a platform moderates its own content. The realistic version of an "unseen platform" is a new surface without labels: a new product feature (e.g. livestream chat), a new market or language, a new client of a moderation vendor, or drifted content after an event.

**Choice.** Treat a new surface as an onboarding process (brief, M7): drift check → small labeled audit sample → evaluation of all candidate models → per-platform threshold and calibration → model choice or adaptation → shadow mode → monitoring. The frozen-embedding model is the **cold-start default** while labels are collected, not the permanent choice.

**Platform as context, not as a feature.** Using the platform to route content, set thresholds, calibrate and report is legitimate, because it reflects different operating conditions. Using it as a model input lets the model learn "content from this platform is usually hateful", which penalizes everyone on high-rate platforms for others' behavior (D-006).

**Experiment (M7).** Simulate audit samples of 50, 100 and 200 items per held-out platform and measure how quickly per-platform thresholds meet the FPR target and how much each model improves with target data.

**Results (M3b; `reports/m3/REPORT.md`, sections 1, 2 and 7).**

| Model (3 seeds) | PR-AUC in-distribution, mean [min, max] | ROC-AUC unseen platform, mean [min, max] | Worst platform ROC-AUC, mean [min, max] |
|---|---|---|---|
| mmBERT-small fine-tuned | 0.870 [0.867, 0.877] | 0.686 [0.663, 0.702] | 0.618 [0.583, 0.640] |
| mmBERT-small LP-FT | 0.876 [0.866, 0.881] | 0.681 [0.667, 0.691] | 0.621 [0.576, 0.647] |
| *Reference: TF-IDF + LogReg (deterministic)* | 0.859 | 0.702 | 0.641 |
| *Reference: Qwen3-Embedding-0.6B + LogReg (deterministic)* | 0.863 | 0.750 | 0.625 |

- **Seeds matter as much as the method.** The spread across seeds on unseen platforms (0.663–0.702) is as large as the differences between models in D-015. Single-seed comparisons of fine-tuned models are therefore unreliable on this dataset.
- **LP-FT does not help here.** Averaged over seeds it matches plain fine-tuning (0.681 vs 0.686). Per platform (seed 42) it is significantly better on Truth Social (+0.053 PR-AUC, paired CI [+0.030, +0.074]) and significantly worse on YouTube (−0.109, [−0.162, −0.051]), so the effect is platform-specific, not a general fix.
- **The frozen embedding model remains the most robust choice for new platforms:** its mean ROC-AUC on unseen platforms (0.750) is above every fine-tuned and LP-FT run.
- **Why LP-FT may not help:** with ~2,200 training texts the probe stage converged early (best probe step 75–300), and the full fine-tuning afterwards reused the plain fine-tuning learning rate (5e-5) instead of a rate tuned for the LP-FT stage, which may still move the features far from the pretrained ones regardless of the head's starting point. A smaller fine-tuning learning rate and more data per platform are the untested levers.

**Addendum to D-015 (after M3b).** Two statements in D-015 relied on the single seed 42 and do not hold across seeds:
- "Fine-tuned mmBERT is the weakest text model on unseen platforms": across three seeds it is on par with TF-IDF and frozen mmBERT (mean ROC-AUC 0.686 vs 0.702 and 0.703). Seed 42 was its worst seed. The conclusion that frozen Qwen3 embeddings generalize best still holds.
- The trans-community slice warning (3.0% vs 1.4% FPR): across fine-tuning seeds the slice FPR ranges from 1.2% to 3.0%, so the earlier gap is within seed noise.

---

## D-018: A written, graded anti-trans hate policy

**Context.** Platforms enforce written policies, not labels. Policy-following models such as gpt-oss-safeguard classify content against a policy supplied at inference time (OpenAI, 2025), so the policy itself becomes a reviewable artifact that can change without retraining.

**Choice.** `configs/policies/anti_trans_hate_v1.md` defines four levels, following the structure of OpenAI's sample policy for gpt-oss-safeguard (goal, definitions, coded levels with sub-codes, decision rules, output format):
- **AT0 — not anti-trans hate**, explicitly covering neutral news, support, **counter-speech**, **reclaimed in-group language** and policy disagreement without hostility. These are the false-positive categories found in M2 (`reports/m2/ERROR_ANALYSIS.md`).
- **AT1 — hostility**, the VEEM *initial state*: contempt, ridicule, anger, othering.
- **AT2 — dehumanization and identity denial**, a VEEM *initial manifestation*: slurs, pathologizing, predator/groomer framing, identity denial, "ideology/cult/contagion" framing, promoting anti-trans campaigns.
- **AT3 — exclusion and violence**, a VEEM *extremist manifestation*: calls for exclusion, removal of rights as punishment, targeting individuals, threats or celebration of violence.

**Rationale.**
- The levels operationalize the VEEM states used in the owner's MSc thesis, so the graded output connects detection to radicalization stages instead of a yes/no label.
- Examples are **descriptions of behavior**, not quoted or invented posts, so the policy is publishable and does not double as a list of hateful sentences.
- Decision rules settle the cases M2 got wrong: choose the highest applicable level; quoting counts as AT0 only when the content rejects or neutrally reports it; ambiguous or very short content is AT0.

**Mapping to TIDEs.** TIDEs is binary, so P(level ≥ 1) is the binary score. The graded output is reported descriptively and can be checked against Counter's radicalization levels if access is granted.

**Limitations.** The policy was written by the project, not by a trust and safety team or trans community members, and has not been tested on a golden set yet. Policy wording is a hyperparameter: changing it changes results, so it is versioned (`v1`).

---

## D-019: Scoring LLM classifiers by answer-token probabilities, with prefix caching

**Context.** Generative models answer in text, but the evaluation protocol needs a continuous score (PR-AUC, thresholds, calibration). The CPU budget also rules out reprocessing a ~900-token policy for each of 3,509 items.

**Choice.**
- **Answer-token probabilities.** The prompt ends right before the answer ("Level: " for the policy model, "Safety:" for Qwen3Guard). One forward pass gives the log-probabilities of the allowed answer tokens: digits 0–3, or Safe / Controversial / Unsafe (softmax over the candidates only). The binary score is the **log-odds** log P(level ≥ 1) − log P(level 0); the graded score is the expected level. (The first version used P(level ≥ 1) directly; see the correction below.) No text is generated, so scoring is deterministic and cheaper than generation. Token boundaries were checked against the real tokenizers: Qwen3 splits "Level: 2" into `Level`, `:`, ` `, `2`, so the prompt ends with the space and the candidates are bare digits.
- **Prefix caching.** Everything before the content is identical for all items. Its key/value cache is computed once and copied for each item, so only the item's own tokens and a short suffix are processed. A unit test checks that cached and uncached scoring give the same probabilities.

**Models.**
- **Qwen3Guard-Gen-0.6B** (Apache-2.0): an off-the-shelf guard with a **fixed** built-in policy (categories such as Violent, Unethical Acts, Politically Sensitive Topics; no dedicated hate category, no custom policy). It shows what a generic guard catches without our definitions. Its instructions follow the content in its template, so only the 202 tokens before the content are cached.
- **Qwen3-1.7B** (Apache-2.0, thinking disabled): a small instruction model reading our policy as the system message, i.e. "bring your own policy" on CPU. Qwen3.5-2B (2026) is newer but multimodal with hybrid linear attention; it will be benchmarked for CPU speed before being considered.
- **gpt-oss-safeguard-20b** (Apache-2.0): the purpose-built policy reasoner, run in a Kaggle GPU notebook through Ollama (its MXFP4 build is ~14 GB and fits one T4). The notebook embeds the same policy (a test keeps them identical) and stores only item ids, levels and timings — no post text and no model reasoning. Its levels are discrete, so its ranking metrics include ties. These are GPU-notebook results, not reproduced by `make` on CPU.

**First Kaggle tests (5 items, `LIMIT = 5`).** The first run fell back to the CPU: the Ollama installer did not detect the GPU, the log reported `library=cpu` with 0 B VRAM, and items took 35–242 s. The notebook now requires a GPU, installs `pciutils` so the installer detects it, and checks `ollama ps`. On a T4 the same 5 items took 10.3 s on average (Ollama 0.40.16, reasoning effort "low", no parse failures). **The levels differed between the CPU and GPU runs** even at temperature 0, because floating-point differences change long reasoning chains. Results from reasoning models are therefore tied to hardware and runtime, and the run metadata records both. The full run uses both T4s (one Ollama server per GPU) and a fixed random item order.

**Correction: log-odds instead of probabilities.** The first full CPU run scored items by P(level ≥ 1), stored rounded to six decimals. Qwen3-1.7B with the policy is extremely confident: for 1,303 of 3,509 items, P(level 0) rounded to 0, so all of them had the score 1.0. The top of the ranking was one large tie that contained more than 5% of the negatives, so tie-aware recall at 5% FPR was 0 and no validation threshold met the FPR target (the model flagged nothing). The probabilities themselves were fine; the information was lost by saturation. Log-odds computed in float64 from the log-softmax keep the ordering (the scores span roughly −35 to +36, with no ties among 3,509 items), and log-odds is monotone in P(level ≥ 1), so nothing else in the method changes. The re-run reproduced the first run's probabilities to within 1e-6. Lesson: with confident generative models, check score ties before reading low-FPR metrics. A unit test now covers saturated probabilities.

**Not used.** Free-text generation with parsing on CPU (slower, non-deterministic formatting failures) and NLI zero-shot classifiers (superseded, D-012).

**References.**
OpenAI. (2025, October 29). *gpt-oss-safeguard technical report*. https://openai.com/index/gpt-oss-safeguard-technical-report

OpenAI. (n.d.). *gpt-oss-safeguard* [Code repository, including an example spam policy]. GitHub. Retrieved November 19, 2026, from https://github.com/openai/gpt-oss-safeguard

Qwen Team. (2025). *Qwen3Guard technical report*. arXiv. https://arxiv.org/abs/2510.14276

---

## D-020: M4 results — zero-shot policy models generalize; gpt-oss-safeguard is a strong decision rule

**Context.** Three zero-shot models were scored on all 3,509 TIDEs items and evaluated with the same protocol as the trained models (`reports/m4/REPORT.md`). Qwen3Guard-Gen-0.6B and Qwen3-1.7B + policy run on CPU (`make score-llm evaluate-llm`, log-odds scores, D-019). gpt-oss-safeguard-20b ran in the Kaggle GPU notebook (2 × T4, Ollama 0.40.16, reasoning effort "low", policy hash checked, 0 unparsed answers); its levels were imported with `scripts/import_safeguard.py`. These are **GPU-notebook results** that `make` on CPU does not reproduce; `make evaluate-llm` skips the model when its levels have not been imported.

**Results (all from `reports/m4/REPORT.md`).** Operating point = threshold chosen on validation for ≤5% FPR.

| Model | Test PR-AUC (random split) | Operating point: test recall / FPR | LOPO ROC-AUC mean / worst | LOPO recall @5% FPR mean | Time per item |
|---|---|---|---|---|---|
| TF-IDF + LogReg (trained) | 0.859 | 0.527 / 0.037 | 0.702 / 0.641 | 0.165 | – |
| Qwen3-Embedding-0.6B + LogReg (trained head) | 0.863 | 0.434 / 0.040 | 0.750 / 0.625 | 0.205 | – |
| mmBERT-small fine-tuned (seed 42) | 0.877 | 0.580 / 0.057 | 0.663 / 0.583 | 0.133 | – |
| Qwen3Guard-Gen-0.6B, built-in policy | 0.706 | 0.226 / 0.064 | 0.745 / 0.579 | 0.166 | 0.51 s (CPU, 4 threads) |
| Qwen3-1.7B + our policy | 0.767 | 0.257 / 0.030 | 0.765 / 0.611 | 0.244 | 0.84 s (CPU, 4 threads) |
| gpt-oss-safeguard-20b + our policy | 0.703 | 0.584 / 0.054 | 0.713 / 0.644 | 0.326 | 4.4 s (one T4; p95 12.1 s) |

**Interpretation.**
- **In distribution, trained models rank best.** Both policy models are clearly below TF-IDF in PR-AUC (Qwen3-1.7B −0.091, CI [−0.148, −0.033]; gpt-oss-safeguard −0.155, CI [−0.207, −0.102]). A model trained on 2,458 labelled items from the same platforms has learned the annotators' boundary, including platform cues (D-008), which a zero-shot model cannot know.
- **Ranking metrics understate gpt-oss-safeguard.** It answers one of four levels, so its "score" has only four values. PR-AUC and ROC-AUC interpolate across large ties, which penalizes it. As a **decision rule** it is strong: at "level ≥ 1" (the threshold validation picked) it reaches test recall 0.584 at FPR 0.054 with precision 0.89 — the same operating point as fine-tuned mmBERT (0.580 / 0.057), with no training at all. It also has the highest mean recall at 5% FPR on unseen platforms (0.326) and the best worst-platform ROC-AUC (0.644, level with TF-IDF's 0.641). For a moderation system the decision quality at a fixed FPR matters more than a full ranking.
- **Hard cases.** Of the 25 transphobic test posts that TF-IDF ranked lowest (the M2 error-analysis set), gpt-oss-safeguard flags 10; the next best model flags 4. Reasoning over the policy helps where surface cues fail. It still flags 5 of TF-IDF's 25 worst false positives.
- **Unseen platforms.** Zero-shot models cannot learn the platform shortcut, and they generalize at least as well as anything trained on TIDEs. Qwen3-1.7B + policy has the highest mean LOPO ROC-AUC (0.765) and beats TF-IDF in PR-AUC on held-out Reddit (+0.125, CI [+0.009, +0.229]) and Truth Social (+0.034, CI [+0.013, +0.056]). gpt-oss-safeguard beats TF-IDF and frozen Qwen3 embeddings on held-out Truth Social (CIs exclude 0); elsewhere the CIs include 0. Its fixed threshold transfers imperfectly: test FPR at "level ≥ 1" ranges from 0.3% (YouTube, where validation chose level ≥ 2) to 9.6% (Truth Social), so a new platform still needs a threshold check on a labelled sample (D-017).
- **The written policy matters.** Same model family and scoring: our policy on Qwen3-1.7B beats the generic Qwen3Guard by +0.062 PR-AUC in distribution (CI [+0.006, +0.113]); on held-out platforms its PR-AUC is higher on 3 of 4, with CIs excluding zero on Reddit and YouTube. Model size differs (1.7B vs 0.6B), so this is not a clean ablation of the policy alone.
- **Graded levels (section 7).** gpt-oss-safeguard: 23.8% of AT0 items are labelled transphobic, versus 87.8% (AT1), 95.4% (AT2) and 89.7% (AT3, only 39 items). It flags 28.1% of all items while 42.7% are labelled transphobic: it applies the policy more strictly than the TIDEs annotators, whose definition of transphobia is broader than our AT1 threshold. Qwen3-1.7B's levels are much noisier (AT1 55.4% positive) and it uses AT3 far more often (854 items vs 39). TIDEs has binary labels only, so this checks monotonicity, not the grading itself; Counter (graded, optional) would be needed for that.
- **Over-enforcement.** At the operating point, gpt-oss-safeguard flags 4 of 63 non-transphobic posts from trans-community subreddits (6.3%, Wilson CI [2.5%, 15.2%]) versus 0 of 67 from other Reddit communities in the random split; with Reddit held out it is 2.6% vs 2.0%. Qwen3-1.7B flags 0 of 63. The slice is small, so this is a signal to monitor, not a conclusion. Reclaimed in-group language is a known failure mode of policy classifiers and belongs in the M6 audit.

**Cost.** Compute time per 1,000 posts, from the measured mean times: Qwen3Guard-0.6B 8.5 min and Qwen3-1.7B 13.9 min on 4 CPU threads; gpt-oss-safeguard-20b 73 min on one T4 at low reasoning effort (37 min with two T4s in parallel). Inference time of the trained models was not measured separately; it is a single small forward pass per post (M7 will measure it for the cascade). Neither is cheap enough to score every post on a large platform; both fit a cascade where a cheap model screens and the policy model judges the uncertain or high-risk band (M7).

**Limitations.** One policy version and one prompt; no prompt tuning, by design, to avoid fitting the test set. Content truncated at 512 tokens for the CPU models. gpt-oss-safeguard results depend on hardware and runtime (D-019) and were produced once. Qwen3Guard's built-in categories do not target hate, so it is a reference point, not a fair competitor. Qwen3-1.7B's scores are poorly calibrated (test ECE 0.067 after Platt scaling on validation, vs 0.037–0.049 for the trained models).

**Consequence for M7.** Trained models are best in distribution; policy models are best on new platforms and on hard cases. This argues for a cascade (trained model first, policy model on the uncertain band) and for using a policy model on a new platform until labelled data exists, with the threshold checked on an audit sample (D-017).

---

## D-021: Reasoning-effort pilot for gpt-oss-safeguard (pre-registered)

*Written before the pilot ran; the results are added below without changing the rule.*

**Context.** gpt-oss-safeguard ran once, at low reasoning effort (D-020). The effort level could matter later: M5 tests whether retrieval fixes hard cases, and more reasoning might fix some of them already; M6 uses the model as a second annotator. Both need one fixed reference setting. The full cost-quality curve belongs to M7.

**Options.** (a) Rerun all 3,509 items at medium effort: the cleanest comparison, but the most GPU time and the cost of medium effort is unknown. (b) Decide at M7: no cost now, but M5 and M6 would then build on a setting that was never checked. (c) A paired pilot on a sample now.

**Choice: (c).**
- **Items:** 500 items sampled at random (seed 42) from the random split's **train and validation** items. Test items are excluded, so choosing the effort level does not look at the test set used in later comparisons. The full run already scored these items at low effort.
- **Runs:** one Kaggle session (`notebooks/m4b_gpt_oss_safeguard_effort_pilot_kaggle.ipynb`) scores the items at **medium** effort and then again at **low** effort. The low-effort repeat against the full run measures **run-to-run variation**, which D-019 showed is real on this runtime. Medium against the low repeat is the **effort effect** under the same session conditions.
- **Metric:** the policy decision "level ≥ 1" against the TIDEs label, summarized by **balanced accuracy** (mean of recall and specificity), with recall and false-positive rate reported separately. gpt-oss-safeguard is a decision rule, not a ranker (D-020), so threshold-free ranking metrics are not used. Paired bootstrap CIs (2,000 resamples) and an exact McNemar test on the items where exactly one run is correct. Level agreement (exact, within one level, quadratic weighted kappa) is reported but not used in the rule.
- **Decision rule:** adopt medium effort as the reference for M5 and M6 **only if** (1) the 95% CI of its balanced-accuracy gain over the low repeat lies above zero **and** (2) the gain is larger than the run-to-run change (|low repeat − full run|). Otherwise keep low effort. The time per item is reported for M7 but is not part of the rule.
- **Analysis:** `scripts/analyze_effort_pilot.py` → `reports/m4/EFFORT_PILOT.md` and `effort_pilot.json`. Tested end to end on simulated files before the run.
- **Failed requests** (time limit of 600 s per item, lost connection, server error) are not model answers. Items with a failed request in either pilot pass are excluded from all comparisons and their number is reported; unparsable answers still count as level 0, as in the full run. *(Added after a first 5-item test run on Kaggle stopped with an error whose text was lost when the session was restarted; no pilot results existed at that point.)*
- **Diagnostics and a secondary analysis** *(added after the 5-item format check, before the 500-item run)*: the check showed medium effort at about 9× the time per item of low (45.6 s vs 5.2 s per GPU) and 1 of 5 medium answers without a parsable level. The pilot notebook now also stores why generation stopped (`done_reason`: finished or cut off at the length limit), the number of generated tokens and the answer length, all without text. The report adds a secondary comparison on items that both passes answered in the expected format. The decision rule is unchanged: an unparsable answer is a failed moderation decision and counts as level 0.
- **Context window** *(added before the 500-item run)*: the Ollama server log of the format check shows that Ollama chose a context window of 4,096 tokens on a T4 (`default_num_ctx=4096`) and that context shifting is disabled for this model. The prompt (policy + post) takes about 1,040–1,170 tokens, so long medium-effort reasoning can fill the window before the answer is written. The log of the first GPU confirms this for the unparsable item: a 1,170-token prompt, 2,926 generated tokens, 4,096 tokens in total, `truncated = 1`. The other medium-effort requests in that log generated up to about 700 tokens. Both pilot passes therefore run with `num_ctx = 8192`, which adds only about 0.1 GB of cache to the ~12.2 GB the model uses. The full run used the 4,096 default; at low effort it produced no unparsable answers in 3,509 items, so the limit did not bind there, and the low-repeat vs full-run comparison remains a valid estimate of run-to-run variation (any effect of the setting is included in it). Answers cut off even at 8,192 tokens still count as failures.

**Rationale.**
- A paired design on the same items removes item-to-item variation, so 500 items give much tighter CIs than two independent samples would.
- Without the low-effort repeat, any medium-vs-low difference could be runtime noise.
- Fixing the rule before seeing results prevents choosing the metric that favours one setting.

**Limitations.**
- "Better" means closer to the TIDEs annotators' binary labels, not closer to our policy. A model that follows the policy more strictly could score lower (D-020: the policy is stricter than TIDEs). Whether the levels themselves improve can only be judged with graded labels (owner golden set, Counter).
- With 500 items, small effects may stay inside the CI; the CI shows this.
- The pilot items appear in the test sets of the leave-one-platform-out schemes, as every item does in one of them. The effect on later LOPO results is limited to a single binary choice.

**Results (500 items, run on Kaggle 2 × T4; `reports/m4/EFFORT_PILOT.md`).** No request failed; all 1,000 answers came back.
- **No effect of effort.** Balanced accuracy: low (full run) 0.759, low (repeat) 0.752, medium 0.751. Medium − low (repeat): −0.001, 95% CI [−0.020, +0.018], McNemar p = 1.0. Run-to-run change: −0.007, CI [−0.020, +0.006]. Neither condition of the rule holds, so **low effort stays the reference for M5 and M6**. The CI also bounds the possible gain: on this sample, medium is unlikely to be better than low by more than about 2 points of balanced accuracy.
- **Medium changes few decisions.** Its decisions match the low repeat on 95.6% of items, against 98.2% for the two low runs. Levels agree less (quadratic weighted kappa 0.871 vs 0.954): more reasoning moves some items between levels without making the binary decision more accurate. Recall and FPR both fall slightly at medium (−0.013 and −0.011, CIs include 0), so medium is, if anything, marginally more conservative.
- **Cost.** Wall-clock time for 500 items on two T4s: medium 3,672 s, low 999 s, i.e. **3.7× the GPU time**. Median generated tokens: 167 (medium) vs 76 (low); 95th percentile 1,157 vs 341. The 5-item format check had suggested about 9×, so the 3.7× figure from the full sample replaces that estimate.
- **Runaway reasoning.** 3 of 500 medium answers (0.6%) were still cut off at 8,192 tokens (7,156–7,159 generated tokens), each after about 187 s; low effort never exceeded 607 tokens. Excluding them changes nothing (secondary analysis: +0.001, CI [−0.018, +0.019]). In production, a reasoning model needs a hard token budget and a fallback for answers that hit it.
- **Measurement note for M7.** The notebook assigns items to the two servers round-robin while two worker threads run, so an item can wait behind another one on the same server; the item after each cut-off answer shows this (about 184–196 s). Per-item seconds therefore include queueing. Their sum equals about twice the wall-clock time (7,334 s vs 3,672 s), so the means are valid as GPU-seconds per item, but not as latency per request. The M7 cascade measures latency with one worker per server.

**Consequence.** M5 and M6 use gpt-oss-safeguard at low effort with the full-run levels from M4. Reasoning effort is a cost knob, not a quality knob, for this task and label set; M7 keeps low effort unless the golden set (graded labels) shows that medium improves the levels themselves.


---

## D-022: Two separate policy constructs first (AT severity and VEEM stage), a combined policy later

**Context.** Step C compared the AT policy (D-018) with the VEEM codebook of the owner's MSc thesis (Scheffel, 2024), which operationalizes the three radicalization states of Baruch et al. (2018) for transphobia and adds the categories *None* and *Interventions* for annotation. The comparison showed that the two measure different things:
- **AT (v1)** grades the **severity of the content**: hostility → dehumanization and identity denial → exclusion and violence.
- **VEEM** grades the **state of radicalization** the content expresses: internal feelings (initial states) → outward behavior such as adopting narratives, opposing rights and spreading content (initial manifestations) → group-shared escalation such as recruitment, criminality, extremist membership and violence (extremist manifestations).
- They agree at the ends (hostility ≈ initial states; violence ≈ extremist manifestations) but not in between. Examples: recruitment is AT2 but VEEM stage 3; slurs and identity denial are AT2 but have no state of their own in VEEM; grievance against authorities is AT0 when not hostile but a VEEM initial state; counter-speech is AT0 but its own VEEM category (*Interventions*).

**Options.** (a) Rewrite AT into a VEEM-faithful v2 now. (b) Merge both into one combined construct now. (c) **Keep both constructs separate, score every item under both, analyze how they relate, and only then design a combined policy.**

**Choice: (c)** (owner's decision).
- `configs/policies/veem_transphobia_v1.md` paraphrases the thesis codebook (attributes in our own words, no example posts) and the thesis definition of violent transphobic extremism. Output: `Stage: 0–4` with 0 = none, 1–3 = the VEEM states, 4 = interventions.
- The AT policy stays unchanged (v1), so the M4 results remain the reference.
- The same models score all 3,509 items under the VEEM policy: Qwen3-1.7B on CPU, gpt-oss-safeguard-20b in a Kaggle notebook at low reasoning effort (D-021). The Kaggle notebook pins Ollama to 0.40.16, the runtime of the M4 run, because reasoning-model outputs depend on the runtime (D-019); its first 5-item check had installed 0.40.17.
- The analysis cross-tabulates AT levels against VEEM stages per model, measures their association, and checks both against the TIDEs labels. The combined policy (v2) is designed from that evidence, and later validated on graded labels (owner golden set, Counter).

**Rationale.**
- Merging two constructs before knowing how they relate would hide which one carries the signal and where they disagree.
- Running both under identical models and prompts isolates the effect of the policy text itself, a result in its own right: how much does the wording of a moderation policy change automated decisions?
- The thesis found low agreement between annotators and the clusters; an explicit, separately measurable codebook is the precondition for the golden set in M6.

**Results** (`make score-veem evaluate-veem`; `reports/m4c/CONSTRUCTS.md`, `reports/m4c/REPORT.md`; gpt-oss rows are GPU-notebook results). All 3,509 items, both models, both policies; same prompts, scoring and runtime (Ollama 0.40.16) apart from the policy text. The gpt-oss VEEM run had no failed requests, no unparsable answers and no cut-offs.

| | Qwen3-1.7B (CPU) | gpt-oss-safeguard-20b (GPU) |
|---|---|---|
| Kendall's tau-b, AT level vs VEEM stage (stages 0–3) | 0.729 | 0.839 |
| Binary decisions agree (Cohen's kappa) | 82.9% (0.659) | 94.3% (0.862) |
| Flags: AT / VEEM | 49.4% / 65.3% | 28.1% / 29.9% |
| Balanced accuracy vs TIDEs, VEEM − AT | −0.024 [−0.037, −0.012] | +0.007 [−0.001, +0.016] |
| Test PR-AUC (random split): AT / VEEM | 0.767 / 0.616 (expected stage: 0.773, exploratory) | 0.703 / 0.714 |
| Mean ROC-AUC on unseen platforms: AT / VEEM | 0.765 / 0.726 (expected stage: 0.741) | 0.713 / 0.719 |
| Items in S4 interventions | 0 | 217 |

**Interpretation.**
- **The constructs are related but not interchangeable.** With the larger model they agree closely on the binary decision (kappa 0.86) and are strongly rank-correlated (tau-b 0.84). The disagreements are systematic: most AT1 items become S2 rather than S1 (305 vs 175 for gpt-oss), because the VEEM codebook places opposition to trans rights and the adoption of narratives in initial manifestations; AT2 maps almost entirely to S2 (376 of 409); AT3 splits between S2 and S3, since calls to exclude are often opposition to rights rather than group-shared escalation. S3 is rare (15 items): TIDEs contains few signs of recruitment, extremist membership or calls to violence.
- **VEEM is better graded.** For gpt-oss, the share labelled transphobic rises from 22.6% (S0) to 81.5% (S1) and 91.8% (S2); for Qwen3-1.7B from 10.5% (S0) through 44.2% and 69.0% to 87.3% (S3), a cleaner ordering than the AT levels of the same model (AT2 held only 30 items). For the small model, ranking by the expected stage recovers the ordering that the binary P(stage 1–3) score discards (test PR-AUC 0.773 vs 0.616); this score was not pre-specified and is reported as exploratory.
- **Interventions are a real category, and only the larger model uses it.** gpt-oss put 217 items in S4, 194 of which it had rated AT0 under the AT policy; Qwen3-1.7B never chose S4 (P ≤ 0.0012). 25.3% of the S4 items carry a transphobic TIDEs label (base rate 42.7%): posts that quote or argue with transphobic content, where the policy and the TIDEs annotators disagree. They are prime candidates for the label-noise analysis in M6.
- **For binary moderation the policy wording matters little at the larger model's scale**, but it matters a lot for the small model, where the broader VEEM initial states flag 16 points more items at a higher false-positive rate. Over-enforcement on trans-community spaces is slightly higher under VEEM for gpt-oss when Reddit is unseen (slice FPR 4.2% vs 2.6%; other Reddit communities 1.8% vs 2.0%).

**Consequence for policy v2.** The evidence supports a combined construct with the **VEEM stage as the primary, ordinal axis** (it grades more cleanly and covers interventions) and the AT distinctions as **attributes within stages** (dehumanization and identity denial, slurs, targeting of individuals), which the stage alone does not express. The design is decided with the owner and validated on graded labels (owner golden set, Counter) before it replaces either policy.

**Not used.** The thesis's transphobic-extremism dictionary and call-for-violent-action dictionary stay out of the repository: they contain slurs, are partly derived from sources with restrictive terms (Hatebase), and lexicons were weak here (M2). They may be shared by the author for research purposes only, and would be used locally (for example as weak supervision) only if a validated approach from recent trust-and-safety research supports it. The thesis's author- and engagement-based features are not used either (post content and post-level metadata only).

**References.**
Baruch, B., Ling, T., Warnes, R., & Hofman, J. (2018). Evaluation in an emerging field: Developing a measurement framework for the field of counter-violent-extremism. *Evaluation, 24*(4), 475–495. https://doi.org/10.1177/1356389018803218

Scheffel, T. R. (2024). *Combating transphobic behavior on X (Twitter) – A system for identifying, analyzing, and predicting the radicalization of transphobic tweets* [Unpublished master's thesis]. University of Potsdam.

---

## D-023: New repository `transphobic-radicalization-detection`

**Context.** The project's first repository showed an AI assistant as author of most commits and pull requests, although research direction, decisions and review came from the owner. The history was rewritten so that the owner is the author and AI assistance is disclosed with an `Assisted-by: Claude Code (Anthropic)` trailer (README, section "Author and AI assistance"), but the platform kept the original commits on its pull-request pages. The owner also wanted a name closer to the thesis this project builds on (Scheffel, 2024; D-022).

**Choice.** Move the rewritten history to a new repository, `transphobic-radicalization-detection`, and retire the old one.
- The name states the thesis focus: detecting transphobic **radicalization** (VEEM states), not only hate.
- The Python package stays `hate_detection`: renaming it would touch every module and test for no functional gain.
- The descriptions of the ten merged pull requests are archived in `docs/history/pull_requests_v1.md`, so the milestone summaries and the PR numbers in merge commits stay traceable.

---

## D-024: Owner-labelled golden set with both constructs (step A)

*Design and analysis plan written before any label exists.*

**Context.** TIDEs has binary labels only, so neither the AT levels nor the VEEM stages have been validated (D-020, D-022). The owner's thesis found low agreement between annotators (best pair Krippendorff's alpha 0.70–0.74) and between annotators and clusters (about 0.10; Scheffel, 2024), so graded labels need an explicit codebook and a measured agreement.

**Choice.**
- **Sample:** 200 items from all of TIDEs, stratified by gpt-oss-safeguard's VEEM stage (M4c) × platform, with fixed targets per stage (S0 60, S1 40, S2 45, S3 15, S4 40) spread evenly over platforms; rare stages are over-represented. Every item carries an inverse-probability weight (stratum size / sample size), so estimates can be weighted back to the full dataset (`configs/golden.yaml`, `scripts/build_golden.py`, `make golden-sample`). Ids, strata and weights are committed in `reports/golden/`; the text stays in `data/golden/`.
- **Labels:** for every item one VEEM category (S0–S4, the thesis's five annotation categories) and one AT level (AT0–AT3), plus an *unsure* flag. Both codebooks are the policy files themselves.
- **Blind and in random order:** the annotation page shows only the post text (no model output, TIDEs label, platform or community), in a fixed random order, so any prefix is usable if labelling stops early.
- **Annotation page:** a self-contained offline HTML file (never published, because it contains post text) that stores progress in the browser and exports ids and labels only.

**Analysis plan (fixed before labelling).**
1. **Model and policy vs owner:** for gpt-oss-safeguard and Qwen3-1.7B under each policy, weighted quadratic kappa on the ordinal scale (VEEM S0–S3, AT0–AT3), confusion matrices, and for S4 interventions precision and recall. CIs by bootstrap over items, keeping the stratified design.
2. **Binary labels:** owner VEEM S1–S3 vs the TIDEs label: weighted agreement, and which items disagree (input for M6 label noise).
3. **Construct comparison:** owner AT level vs owner VEEM stage (as in D-022, but on human labels).
4. **Uncertainty:** results with and without *unsure* items.
5. **Agreement ceiling:** a second annotator on a subset of at least 50 items, if one is available; until then, model-vs-owner agreement is reported as agreement with one expert, not with a ground truth.
6. Policy v2 (VEEM stage + AT attributes, D-022) is designed against these labels and must not be tuned on the same items it is evaluated on: if v2 is iterated, the golden set is split into a development and a held-out half first.

**Limitations.** One annotator, who also wrote both codebooks (an expert, but not independent of them); 200 items; stratifying on one model's output favours finding its errors in rare stages, which the weights correct for estimates but not for the choice of which items get a second look.

---

## D-025: The curated slur lexicon is not published

**Context.** Before the repository became public, the owner reviewed what it would publish. The curated keyword list of D-007 is a list of 51 slurs and dehumanizing phrases. Publishing it is common in hate-speech research, but it adds little here: the keyword baseline is weak (test PR-AUC 0.491 against a positive rate of 0.430), and no model is trained on the list.

**Options.** (a) Publish it with a content warning. (b) Publish only hashes of the terms, or a model that uses them. (c) Keep it out of the repository; the author decides about sharing. (A published lexicon such as HurtLex is not affected: it is downloaded from its original source at run time and never committed.)

**Choice: (c).**
- The file is removed from the repository and from its whole history, and listed in `.gitignore`. The list was written for this project and could be misused; the author decides case by case whether to share it, for research purposes only. Because the platform keeps old commits reachable through pull-request pages, the repository was set up again under the same name with the cleaned history; the descriptions of its first two pull requests are archived in `docs/history/pull_requests_v2.md`.
- `lexicon_curated` is optional in `configs/m2.yaml`: `make train-baseline evaluate` skips it when the file is absent and reproduces every other M2 result. The committed M2 report keeps the lexicon's results, produced with the file, and the README marks them.
- Option (b) does not protect anything: anyone can test candidate words against a keyword filter or a hash list, and the vocabulary of slurs is small and widely documented.

**Note.** Several general terms that also describe narratives (for example pathologizing or "groomer" framing) remain in the policy definitions (D-018, D-022), because the policies need to name the behavior they classify. None of the slurs from the list appears elsewhere in the repository.
