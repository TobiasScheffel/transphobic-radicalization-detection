# CLAUDE.md

## Project
`transphobic-radicalization-detection` is an end-to-end, reproducible system for detecting anti-trans hate and grading online radicalization in social media posts. It covers data preparation and leakage auditing, baselines, a fine-tuned transformer, a zero-shot comparison, evaluation that is honest about class imbalance, label noise and annotator disagreement, and a small production-style lifecycle (inference, monitoring, retraining, orchestration).

The full specification is in `docs/PROJECT_BRIEF.md`. Read it before starting or planning any milestone.

## Communication
- Use English everywhere: chat, code, comments, commit messages, PRs and docs.
- Keep chat replies short and scannable, because the owner usually reviews from a phone. Put the details in the PR description and the docs.

## Working rules
- **Honesty:** Report only results that come from actual runs. Never invent or estimate numbers. Every number in the README must be reproducible from committed code and configs with one `make` target. State limitations plainly.
- **Sources:** Cite external sources (datasets, papers, library docs) in APA style in `docs/`.
- **Decisions:** Record non-trivial design decisions in `docs/decisions.md` (context, options, choice, rationale). Explain the method behind them clearly enough that someone can defend them in a technical interview.
- **Scope:** Ask before changing the project scope or adding heavy dependencies. CPU-only PyTorch is expected and fine.

## Git workflow
- Use one feature branch per milestone, e.g. `m1-data`.
- Open a pull request when a milestone is done. Its description covers what changed, how to run it and the results. Ask open questions in chat, not in the PR. Once the owner has answered, record the answers in a **Decisions** section of the PR, written as the owner's decisions; do not leave an "Open questions" section in a PR.
- Never push to `main`. The owner reviews and merges.
- Use Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
- Authorship: commits are authored by the owner (Tobias Scheffel, `57957751+TobiasScheffel@users.noreply.github.com`). End each commit message that Claude helped write with the trailer `Assisted-by: Claude Code (Anthropic)`. Do not add `Co-Authored-By` or session-link trailers. End PR descriptions with the line `Prepared with AI assistance (Claude Code).`

## Code conventions
- Python 3.12 with a `src/` layout (`src/hate_detection/`) and `pyproject.toml`.
- Lint with `ruff` and test with `pytest`. Core logic (splitting, features, metrics, thresholding, drift) has unit tests.
- Pin dependencies. Use `uv` if available, otherwise pip with a pinned requirements file.
- Configs live in `configs/*.yaml`. Use fixed random seeds. Metrics are written as JSON to `reports/`.
- Expose the main entry points as `make` targets (`make data`, `make train-baseline`, `make evaluate`, …).

## Data
- Never commit raw or processed data. `data/` is listed in `.gitignore`.
- Use a download script with checksum verification, pinned to a dataset revision where the host supports it.
- Document provenance, license or terms of use, and known issues of every dataset in `docs/DATA.md`.
- Respect each dataset's terms. Never redistribute data, including through committed samples, test fixtures or notebook outputs. Use synthetic text in unit tests.
- Datasets that need a signed form or gated access are optional. The pipeline must run end to end without them.

## Handling harmful content
- The datasets contain hateful, transphobic and extremist text. Do not quote posts verbatim in the README, docs, PRs or chat. Describe error-analysis categories in your own words, or show short redacted fragments only where they are essential.
- Do not build features from user identities or profile information. Scoring uses post content and post-level metadata only.
- Never name the owner's current or past employers, or their clients, anywhere in the repository, commits, PRs or issues, and never use their data, code or materials.

## Environment constraints (cloud sessions)
- The VM has about 4 vCPUs, 16 GB RAM and no GPU. Design every training run to finish within about 30 minutes on CPU. Use small models, truncated sequences and subsets where necessary, and say which you used.
- Run long jobs in the background and log their progress to a file.
- If a download fails because of the network allowlist, stop and report the exact host that needs to be allowed.
- If pushing changes under `.github/workflows/` is rejected, report it. The owner will add the workflow file through the GitHub web UI.
- GPU work goes into notebooks under `notebooks/` for a free Kaggle GPU. Keep them self-contained (pinned installs, data download with checksum), save their metrics as JSON, and label those results as GPU-notebook results that `make` on CPU does not reproduce.

## Orchestration
- Pipelines (train → evaluate → promote; monitor → retrain) live as an Airflow DAG in `dags/`. They are testable with `docker compose` and covered by a DAG import test in pytest.
- Scheduled runs (e.g. a weekly drift check on a data sample) use GitHub Actions.
