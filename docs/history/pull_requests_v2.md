# Pull requests of the repository's first setup (#1–#2)

Before publication the repository was set up again under the same name, so that the curated term list is removed from the whole history (D-025); pull-request numbering restarted. This file keeps the descriptions of the two pull requests merged before that, unchanged except for headings and the closing AI-assistance line. The merge commits "Merge pull request #1" and "#2" from before D-025 refer to these. Earlier pull requests are in `pull_requests_v1.md`.

| # | Title | Merged (UTC) | Branch |
|---|---|---|---|
| [1](#pr-1) | chore: move to transphobic-radicalization-detection; archive the first repository's PRs | 2026-11-23 | `chore-repo-move` |
| [2](#pr-2) | M4c: VEEM radicalization policy as a second construct, compared with the AT policy | 2026-11-23 | `m4c-veem-policy` |

---

<a id="pr-1"></a>
## #1: chore: move to transphobic-radicalization-detection; archive the first repository's PRs
Merged 2026-11-23 from `chore-repo-move`.

### What changed
- **Project name** `transphobic-radicalization-detection` in the README (title and CI badge), `CLAUDE.md`, `pyproject.toml`, `uv.lock` and the brief. The lockfile only changes the project name; every dependency version is unchanged. The Python package stays `hate_detection`.
- **PR archive** `docs/history/pull_requests_v1.md`: the descriptions of the ten merged PRs of the first repository (titles, merge dates, branches), so the milestone summaries and the PR numbers in older merge commits stay traceable.
- **D-023** in `docs/decisions.md`: why the project moved and why the name changed. The name states the thesis focus, detecting transphobic radicalization (VEEM states), not only hate.

Context: `main` holds the full project history, authored by the owner, with AI assistance disclosed by an `Assisted-by: Claude Code (Anthropic)` trailer and in the README section "Author and AI assistance". A merge commit joins the repository's initial commit; its LICENSE is identical to the project's MIT license, and the project's own `.gitignore` is kept.

### How to run
```bash
make setup && make check
```

### Results
No model changes. CI (lint and tests) passes.

### Decisions
- New repository and name, closer to the thesis; the first repository stays as it is.
- The VEEM policy work continues on `m4c-veem-policy` and comes in its own PR.

---

<a id="pr-2"></a>
## #2: M4c: VEEM radicalization policy as a second construct, compared with the AT policy
Merged 2026-11-23 from `m4c-veem-policy`.

### What changed
- **VEEM policy** `configs/policies/veem_transphobia_v1.md`, a paraphrase of the codebook in the owner's MSc thesis (Scheffel, 2024), based on Baruch et al. (2018). It also includes the thesis definition of violent transphobic extremism and contains no example posts.
  - Stages: 0 none, 1 initial states, 2 initial manifestations, 3 extremist manifestations, 4 interventions.
  - The AT policy stays unchanged.
- **D-022:** the AT and VEEM constructs are kept separate first, every item is scored under both, and the combined policy v2 follows from the evidence. Includes results.
  - The thesis's dictionaries are deliberately excluded: they contain slurs and come partly from sources with restrictive terms. They're available from the author for research purposes only.
- **Scoring (CPU)**
  - `level_scores` takes the set of positive categories, so interventions count as not transphobic.
  - `configs/m4c.yaml` runs Qwen3-1.7B under VEEM with the same prompt and scoring as M4.
  - Optional exploratory score: the expected level, written as a separate model variant.
- **Kaggle notebook** `notebooks/m4c_gpt_oss_safeguard_veem_kaggle.ipynb`. It's built from the effort pilot's robust loop, at low effort, with an 8,192-token context window, and pins **Ollama 0.40.16**, the M4 runtime. The M4 and pilot notebooks regenerate byte-identically.
- **Import:** `import_safeguard.py` gains `--name` and `--positive-levels`.
- **Analysis**
  - `hate_detection.constructs`: cross-tabulation, association (Cramér's V, Kendall's tau-b), decision agreement with Cohen's kappa. Unit-tested.
  - `graded_level_table` takes the set of positive levels.
  - `scripts/compare_policies.py` writes `reports/m4c/CONSTRUCTS.md`.
  - `make score-veem` and `make evaluate-veem`.
- **Tests:** 82 pass. The M4 report regenerates unchanged.

### How to run
```bash
make score-veem      # Qwen3-1.7B under the VEEM policy, ~1 h on 4 CPU threads
make safeguard-notebook   # Kaggle: GPU T4 x2, Internet on, LIMIT = None, Save & Run All; then
uv run python scripts/import_safeguard.py gpt_oss_safeguard_20b_veem_levels.csv \
  --config configs/m4c.yaml --name gpt_oss_safeguard_20b_veem --positive-levels 1 2 3
make evaluate-veem   # -> reports/m4c/REPORT.md and CONSTRUCTS.md
```

### Results
All 3,509 items, both models, both policies. The gpt-oss rows are **GPU-notebook results**, which `make` on CPU does not reproduce. The gpt-oss VEEM run had no failed requests, no unparsable answers and no cut-offs.

| | Qwen3-1.7B (CPU) | gpt-oss-safeguard-20b (GPU) |
|---|---|---|
| Kendall's tau-b, AT level vs VEEM stage | 0.729 | 0.839 |
| Binary decisions agree (Cohen's kappa) | 82.9% (0.659) | 94.3% (0.862) |
| Flags: AT / VEEM | 49.4% / 65.3% | 28.1% / 29.9% |
| Balanced accuracy vs TIDEs, VEEM − AT | −0.024 [−0.037, −0.012] | +0.007 [−0.001, +0.016] |
| Test PR-AUC: AT / VEEM | 0.767 / 0.616 (expected stage 0.773, exploratory) | 0.703 / 0.714 |
| Items in S4 interventions | 0 | 217 |

**Main findings**
- **Related but not interchangeable.** The disagreements are systematic:
  - Most AT1 items become VEEM S2, because opposing rights and adopting narratives are "initial manifestations".
  - AT2 maps almost entirely to S2.
  - S3 is rare in TIDEs (15 items).
- **VEEM grades more cleanly.** For gpt-oss, the share labelled transphobic is 22.6% at S0, 81.5% at S1 and 91.8% at S2. For Qwen3-1.7B it rises from 10.5% to 87.3% across S0–S3.
- **Only the larger model uses "interventions".** gpt-oss put 217 items there, 194 of which it had rated AT0. 25.3% of them carry a transphobic TIDEs label, which makes them candidates for the M6 label-noise analysis.
- **For binary moderation**, the policy wording barely matters for gpt-oss but matters a lot for the small model.

### Decisions
- **Policy v2:** the VEEM stage becomes the primary ordinal axis, and the AT distinctions (dehumanization and identity denial, slurs, targeting individuals) become attributes within the stages. It replaces neither policy until it has been validated on graded labels: first the owner golden set, then Counter.
- **Golden set as the next step:** a sample labelled by the owner under both constructs, with the five thesis categories (none, the three VEEM states, interventions) and an AT level per item. The sample and the annotation page come in the golden-set PR (D-024).

---

Prepared with AI assistance (Claude Code).
