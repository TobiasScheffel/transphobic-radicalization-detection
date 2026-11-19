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
- Settings live in `configs/*.yaml`; code reads them through `fraud_detection.config.load_config`, which resolves paths relative to the project root.
- Every entry point calls `fraud_detection.config.set_seed`, which seeds Python, NumPy and PyTorch (when installed). The default seed is 42.
- Metrics are written as JSON to `reports/`; data and model artifacts are never committed.

**Rationale.** Configs in files rather than command-line flags make a run fully described by a commit hash plus a config path. Seeding in one helper avoids forgetting one of the random number generators.
