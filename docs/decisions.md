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
