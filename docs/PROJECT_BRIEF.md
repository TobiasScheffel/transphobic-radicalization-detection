# Project Brief: listing-fraud-detection

## 1. Problem framing
A marketplace has to detect harmful listings and suspicious behavior at scale. The goal is to reduce members' exposure to harm while limiting friction for legitimate members. This project treats fraudulent job postings as a stand-in for harmful marketplace listings, because both mix free text with structured metadata, are heavily imbalanced, and come with imperfect labels.

The guiding question is: at an acceptable false-positive rate for legitimate listings, how many fraudulent listings can each approach catch, and how robust is that result?

## 2. Data
- **Primary dataset:** EMSCAD, the Employment Scam Aegean Dataset, also published on Kaggle as "Real / Fake Job Posting Prediction". It has about 17,880 postings with text and metadata, and a minority fraud class of roughly 5%. Verify the exact counts, the source and the license before use.
- **Optional dataset for label noise:** "Measuring Hate Speech" (UC Berkeley D-Lab, Hugging Face), which has annotator-level labels. Use it only for the noisy-label milestone. Verify the license (reported as CC BY 4.0).
- Never commit data. Provide `scripts/download_data.py` with checksums, and document everything in `docs/DATA.md`.

## 3. Evaluation protocol (applies to all models)
- **Splits:** Grouped and stratified train/validation/test splits. Remove exact and near-duplicate postings, and group by company or by near-duplicate cluster so that the same entity never appears on both sides of a split. Save the split IDs.
- **Primary metric:** PR-AUC.
- **Operating metrics:** Recall at a fixed false-positive rate (e.g. 1%), precision@k, and the confusion matrix at the chosen threshold.
- **Threshold choice:** Choose the threshold on validation only, then report it on test once.
- **Uncertainty:** Bootstrap confidence intervals on the test metrics.
- **Calibration:** A reliability diagram and the Brier score.
- **Error analysis:** Inspect the top false positives and false negatives qualitatively and categorize them.

## 4. Milestones
Each milestone gets its own branch and pull request, and is done only when the code runs, tests pass and the docs are updated.

**M0 – Scaffold**
- Repo structure, `pyproject.toml`, ruff, pytest, Makefile.
- CI workflow for lint and tests.
- `.gitignore` covering `data/`, a README skeleton, `docs/decisions.md` and `docs/DATA.md`.
- Ask the owner which license to use if none exists yet.

**M1 – Data and leakage audit**
- Download script and data card.
- EDA report: class balance, missing values, text length, metadata fields.
- Exact and near-duplicate detection.
- Leakage audit: features that trivially reveal the label, and cross-split duplicates.
- Grouped stratified split with saved IDs.

**M2 – Baselines (scikit-learn)**
- A trivial baseline and a keyword or rule baseline.
- TF-IDF plus metadata features with Logistic Regression (class weights).
- Optionally one gradient-boosted tree model on the engineered features.
- Full evaluation protocol for all baselines.

**M3 – Fine-tuned transformer (PyTorch / Hugging Face)**
- A small model that trains on CPU within about 30 minutes (truncated sequences, subset if needed), plus an optional notebook for a larger model on a free GPU (Colab or Kaggle).
- Compare against the baselines under the same protocol.
- Explain the training loop, loss weighting and early stopping in `docs/decisions.md`.

**M4 – Zero-shot comparison**
- Zero-shot classification with an NLI-based model via Hugging Face (no paid API needed).
- Compare cost, latency and quality against the trained models.

**M5 – Label noise and robustness**
- Synthetic label-flip experiments (e.g. 5%, 10% and 20% noise) and how each model degrades.
- At least one mitigation (e.g. confident learning or loss reweighting).
- Optionally, annotator disagreement on "Measuring Hate Speech".

**M6 – Production-style lifecycle**
- Batch inference CLI.
- Versioned model artifacts with metadata (data hash, config, metrics).
- Promotion rule: a new model is promoted only if it beats the current one on validation PR-AUC within its confidence interval.
- Drift monitoring (PSI on score and key feature distributions) on a simulated shift.
- Retraining script.
- Airflow DAG (`dags/`) for train → evaluate → promote and monitor → retrain, testable with `docker compose`.
- GitHub Actions scheduled job for the drift check.

**M7 – Documentation**
- README with the problem, approach, results table (only from real runs), how to reproduce, and limitations.
- Model card with intended use, metrics, failure modes, fairness and privacy considerations (e.g. no personal data is used for scoring), and the human-in-the-loop moderation assumption.

## 5. Target repository structure
```
configs/  dags/  docs/  notebooks/  reports/  scripts/  src/fraud_detection/  tests/
Makefile  pyproject.toml  README.md  CLAUDE.md
```

## 6. Non-goals
- No state-of-the-art leaderboard chasing.
- No paid APIs required.
- No hosted always-on infrastructure. Everything runs locally, in CI, or in a cloud session.
