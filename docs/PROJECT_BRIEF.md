# Project Brief: anti-trans-hate-detection

## 1. Problem framing
Platforms have to find hateful and radicalizing content at scale. The goal is to reduce users' exposure to harm, especially for targeted groups, while limiting wrongful enforcement against legitimate speech. Most detection work treats this as a binary problem. In practice, trust and safety teams need **graded** signals: a post expressing hostility calls for a different response than one that dehumanizes a group or calls for violence.

This project focuses on **anti-trans hate** and, more broadly, on **online radicalization**. It builds on earlier unsupervised work by the owner (MSc thesis, University of Potsdam, 2024), which clustered transphobic posts on X into the radicalization states of the Violent Extremism Evaluation Measurement (VEEM) framework (Baruch et al., 2018) and found low inter-annotator agreement. This project moves to supervised, reproducible models on recent, openly documented datasets.

Guiding questions:
1. At an acceptable false-positive rate, how much transphobic content can each approach catch, and does that hold on a **platform the model has never seen**?
2. How well can models grade content by **radicalization level**, and how much of their error is explained by **annotator disagreement**?

## 2. Data
Details, licenses and checksums live in `docs/DATA.md`. Only datasets published in 2025 or later are used.

- **Primary — TIDEs (FAccT 2025).** 3,509 posts and comments about trans topics from Reddit, Truth Social, Tumblr and YouTube, labeled transphobic or not by trans and nonbinary annotators (Lameiro et al., 2025). The authors allow use in academic and non-academic projects. Available now.
- **Graded track — Counter (COLING 2025).** Multilingual posts (English, French, Arabic) annotated with an ordinal radicalization level, a call-for-action flag and named entities; the paper analyzes annotator disagreement (Riabi et al., 2025). CC BY-NC-SA 4.0, access by signed request form. Optional: the project must run without it.
- **Optional — HateDay (ACL 2025).** A representative sample of one day of tweets in eight languages, labeled hateful, offensive or neutral, with a violent / non-violent split for hate in v2 (Tonneau et al., 2025). Gated access; no redistribution. Used, if access is granted, to test behavior at realistic prevalence.
- Never commit data. `scripts/download_data.py` verifies SHA-256 checksums and pins dataset revisions.

## 3. Evaluation protocol (applies to all models)
- **Leakage audit first.** In TIDEs, the source platform and community are strongly associated with the label. Models are trained on text only; metadata that reveals the label is reported, not used as a feature.
- **Splits.** Remove exact and near-duplicate texts and group near-duplicate clusters so that no cluster crosses a split. Two protocols:
  - *In-distribution:* grouped, stratified train / validation / test split.
  - *Cross-platform:* leave-one-platform-out — train on three platforms, test on the fourth.
  Save all split IDs.
- **Binary task (transphobic vs not).** Primary metric PR-AUC. Operating metrics: recall at a fixed false-positive rate (e.g. 1% and 5%), precision@k, and the confusion matrix at the chosen threshold.
- **Graded task (radicalization level).** Macro-F1, quadratic weighted kappa and mean absolute error on the ordinal scale, plus recall on the highest levels and on call-for-action posts.
- **Threshold choice:** on validation only, then reported once on test.
- **Uncertainty:** bootstrap confidence intervals on all test metrics.
- **Calibration:** reliability diagram and Brier score.
- **Error analysis:** inspect top false positives and false negatives and categorize them (e.g. counter-speech, quoting, reclaimed language, sarcasm, coded language), without quoting posts verbatim.

## 4. Milestones
Each milestone gets its own branch and pull request, and is done only when the code runs, tests pass and the docs are updated.

**M0 – Scaffold** *(done)*
- Repo structure, `pyproject.toml`, ruff, pytest, Makefile, CI, license, docs skeleton.

**M1 – Data and leakage audit** *(done)*
- Download script with checksums and pinned revisions; data card.
- EDA report: class balance per platform and post type, text length, missing values.
- Exact and near-duplicate detection.
- Leakage audit: label association with platform, community and post type; cross-split duplicates.
- Grouped stratified split and leave-one-platform-out splits, with saved IDs.

**M2 – Baselines (scikit-learn)** *(done)*
- Trivial baseline and a lexicon baseline built from public sources.
- TF-IDF (word and character n-grams) with Logistic Regression (class weights).
- Full evaluation protocol, in-distribution and cross-platform.

**M3 – Fine-tuned transformer (PyTorch / Hugging Face)**
- A small encoder that fine-tunes on CPU within about 30 minutes (truncated sequences); an optional notebook for a larger model on a free GPU.
- Same protocol as M2; explain the training loop, loss weighting and early stopping in `docs/decisions.md`.

**M4 – Zero-shot comparison**
- Zero-shot classification with an open NLI-based model (no paid API).
- Zero-shot grading against VEEM-inspired level descriptions, evaluated on Counter's radicalization levels if available.
- Compare quality, latency and cost against the trained models.

**M5 – Label noise and annotator disagreement**
- Synthetic label-flip experiments (5%, 10%, 20%) on TIDEs and how each model degrades.
- At least one mitigation (e.g. confident learning or loss reweighting).
- If Counter is available: relate model errors to annotator disagreement.

**M6 – Production-style lifecycle**
- Batch inference CLI and versioned model artifacts with metadata (data hash, config, metrics).
- Promotion rule: a new model is promoted only if it beats the current one on validation PR-AUC beyond its confidence interval.
- Drift monitoring (PSI on scores and key text statistics) on a **real shift**: the held-out platform.
- Retraining script; Airflow DAG (`dags/`) for train → evaluate → promote and monitor → retrain, testable with `docker compose`; GitHub Actions scheduled drift check.

**M7 – Documentation**
- README with the problem, approach, results table (only from real runs), how to reproduce, and limitations.
- Model card with intended use (decision support for human moderators, not automated enforcement), metrics per platform, failure modes, fairness considerations (e.g. false positives on trans users' own speech and reclaimed language), and privacy (no user-level features).

## 5. Target repository structure
```
configs/  dags/  docs/  notebooks/  reports/  scripts/  src/hate_detection/  tests/
Makefile  pyproject.toml  README.md  CLAUDE.md
```

## 6. Non-goals
- No state-of-the-art leaderboard chasing.
- No paid APIs required.
- No hosted always-on infrastructure. Everything runs locally, in CI, or in a cloud session.
- No collection of new data from platforms and no user-level profiling.

## References
Baruch, B., Ling, T., Warnes, R., & Hofman, J. (2018). Evaluation in an emerging field: Developing a measurement framework for the field of counter-violent-extremism. *Evaluation, 24*(4), 475–495. https://doi.org/10.1177/1356389018803218

Lameiro, F., Dunagan, L., Card, D., Gilbert, E., & Haimson, O. (2025). TIDEs: A transgender and nonbinary community-labeled dataset and model for transphobia identification in digital environments. In *Proceedings of the 2025 ACM Conference on Fairness, Accountability, and Transparency (FAccT '25)*. ACM. https://doi.org/10.1145/3715275.3732095

Riabi, A., Mouilleron, V., Mahamdi, M., Antoun, W., & Seddah, D. (2025). Beyond dataset creation: Critical view of annotation variation and bias probing of a dataset for online radical content detection. In *Proceedings of the 31st International Conference on Computational Linguistics* (pp. 8640–8663). Association for Computational Linguistics. https://aclanthology.org/2025.coling-main.578/

Tonneau, M., et al. (2025). HateDay: Insights from a global hate speech dataset representative of a day on Twitter. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)* (pp. 2297–2321). Association for Computational Linguistics. https://aclanthology.org/2025.acl-long.115
