"""Compare gpt-oss-safeguard-20b at medium vs low reasoning effort (pilot, D-021).

Usage: python scripts/analyze_effort_pilot.py MEDIUM_CSV LOW_RERUN_CSV [RUN_INFO_JSON]
       [--config configs/m4.yaml]

MEDIUM_CSV and LOW_RERUN_CSV come from notebooks/m4b_gpt_oss_safeguard_effort_pilot_kaggle.ipynb
(item ids, levels, timings; no text). The low-effort levels of the full run are read
from data/predictions/m4/all/gpt_oss_safeguard_20b.csv (scripts/import_safeguard.py).

Three runs on the same items:
- low (full run): the M4 result
- low (repeat): same settings, run again in the pilot session
- medium: the pilot's medium-effort pass

low (repeat) vs low (full run) measures run-to-run variation; medium vs low (repeat)
is the effect of reasoning effort under the same session conditions. The decision rule
was fixed before the run (D-021). The binary decision is "level >= 1" against the TIDEs
label. Writes reports/m4/effort_pilot.json and reports/m4/EFFORT_PILOT.md. These are
GPU-notebook results: `make` on CPU does not reproduce them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hate_detection.config import PROJECT_ROOT, load_config
from hate_detection.io import sha256_file
from hate_detection.metrics import (
    balanced_accuracy,
    ordinal_agreement,
    paired_decision_comparison,
)

FULL_RUN = "data/predictions/m4/all/gpt_oss_safeguard_20b.csv"
RUNS = ["low_full", "low_repeat", "medium"]
RUN_LABELS = {
    "low_full": "low (full run)",
    "low_repeat": "low (repeat)",
    "medium": "medium",
}


def read_levels(path: str | Path, expected_effort: str | None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str, "error": str})
    if df["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    if "error" not in df.columns:
        df["error"] = ""
    df["error"] = df["error"].fillna("")
    if expected_effort and "effort_used" in df.columns:
        used = set(df.loc[df["error"] == "", "effort_used"])
        if used != {expected_effort}:
            raise ValueError(f"{path}: expected effort {expected_effort!r}, found {sorted(used)}")
    return df


def decide(noise: dict, effect: dict) -> dict:
    """The D-021 rule: adopt medium only if its balanced-accuracy gain over the low
    repeat is significant (95% CI above 0) and larger than the run-to-run change."""
    gain = effect["balanced_accuracy"]
    noise_size = abs(noise["balanced_accuracy"]["diff"])
    significant = gain["ci_low"] > 0
    above_noise = gain["diff"] > noise_size
    return {
        "balanced_accuracy_gain": gain["diff"],
        "gain_ci": [gain["ci_low"], gain["ci_high"]],
        "run_to_run_change": noise_size,
        "gain_ci_above_zero": bool(significant),
        "gain_above_run_to_run_change": bool(above_noise),
        "adopt_medium": bool(significant and above_noise),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("medium_csv")
    parser.add_argument("low_repeat_csv")
    parser.add_argument("run_info", nargs="?")
    parser.add_argument("--config", default="configs/m4.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    seed = cfg["seed"]

    runs = {
        "low_full": read_levels(PROJECT_ROOT / FULL_RUN, None),
        "low_repeat": read_levels(args.low_repeat_csv, "low"),
        "medium": read_levels(args.medium_csv, "medium"),
    }
    if set(runs["low_repeat"]["id"]) != set(runs["medium"]["id"]):
        raise ValueError("The two pilot files do not cover the same items.")
    # Failed requests (timeouts, server errors) are not model answers: exclude those items
    # from every comparison and report them (D-021).
    failed = {
        name: set(runs[name].loc[runs[name]["error"] != "", "id"])
        for name in ("medium", "low_repeat")
    }
    excluded = failed["medium"] | failed["low_repeat"]
    ids = set(runs["medium"]["id"]) - excluded
    if not ids <= set(runs["low_full"]["id"]):
        raise ValueError("Some pilot items are missing from the full run.")
    split = pd.read_csv(
        PROJECT_ROOT / data_cfg["paths"]["splits"] / "random.csv", dtype={"id": str}
    )
    if ids & set(split.loc[split["split"] == "test", "id"]):
        raise ValueError("Pilot items must not include random-split test items (D-021).")

    labels = pd.read_csv(
        PROJECT_ROOT / data_cfg["paths"]["processed"] / "tides.csv", dtype={"id": str}
    )[["id", "label"]]
    items = labels[labels["id"].isin(ids)].sort_values("id").reset_index(drop=True)
    y = items["label"].to_numpy().astype(bool)
    levels, unparsed = {}, {}
    for name, df in runs.items():
        lv = df.set_index("id").loc[items["id"], "level"]
        unparsed[name] = int(lv.isna().sum())
        levels[name] = lv.fillna(0).astype(int).to_numpy()  # unparsed counts as level 0
    flags = {name: lv >= 1 for name, lv in levels.items()}

    per_run = {}
    for name in RUNS:
        f = flags[name]
        per_run[name] = {
            "recall": float(f[y].mean()),
            "fpr": float(f[~y].mean()),
            "balanced_accuracy": balanced_accuracy(y, f),
            "flag_rate": float(f.mean()),
            "unparsed_counted_as_level_0": unparsed[name],
            "level_counts": {str(k): int((levels[name] == k).sum()) for k in range(4)},
        }
        if name != "low_full":
            df = runs[name][runs[name]["id"].isin(ids)]
            per_run[name]["seconds_per_item_mean"] = round(float(df["seconds"].mean()), 3)
            per_run[name]["seconds_per_item_p95"] = round(float(df["seconds"].quantile(0.95)), 3)
            per_run[name]["reasoning_chars_mean"] = round(float(df["reasoning_chars"].mean()), 1)
            if "done_reason" in df.columns:  # diagnostics added to the pilot notebook (D-021)
                unparsed_rows = df[~df["parse_ok"].astype(bool)]
                per_run[name]["unparsed_by_done_reason"] = {
                    str(k): int(v)
                    for k, v in unparsed_rows["done_reason"].value_counts(dropna=False).items()
                }
                per_run[name]["eval_tokens_mean"] = round(float(df["eval_count"].mean()), 1)

    noise = paired_decision_comparison(y, flags["low_repeat"], flags["low_full"], seed=seed)
    effect = paired_decision_comparison(y, flags["medium"], flags["low_repeat"], seed=seed)
    effect_vs_full = paired_decision_comparison(y, flags["medium"], flags["low_full"], seed=seed)
    # Secondary analysis, not part of the decision rule: only items that both pilot passes
    # answered in the expected format.
    parsed_both = np.ones(len(y), dtype=bool)
    for name in ("medium", "low_repeat"):
        parsed_both &= ~runs[name].set_index("id").loc[items["id"], "level"].isna().to_numpy()
    effect_parsed = paired_decision_comparison(
        y[parsed_both], flags["medium"][parsed_both], flags["low_repeat"][parsed_both], seed=seed
    )
    result = {
        "n_items": int(len(y)),
        "excluded_failed_requests": {
            "medium": len(failed["medium"]),
            "low_repeat": len(failed["low_repeat"]),
            "items_excluded": len(excluded),
        },
        "positive_rate": float(y.mean()),
        "per_run": per_run,
        "run_to_run_low_repeat_minus_low_full": noise,
        "effort_effect_medium_minus_low_repeat": effect,
        "medium_minus_low_full": effect_vs_full,
        "level_agreement": {
            "low_repeat_vs_low_full": ordinal_agreement(levels["low_repeat"], levels["low_full"]),
            "medium_vs_low_repeat": ordinal_agreement(levels["medium"], levels["low_repeat"]),
        },
        "time_ratio_medium_over_low_repeat": round(
            per_run["medium"]["seconds_per_item_mean"]
            / per_run["low_repeat"]["seconds_per_item_mean"],
            2,
        ),
        "secondary_effort_effect_parsed_answers_only": {
            "n_items": int(parsed_both.sum()),
            **effect_parsed,
        },
        "decision": decide(noise, effect),
        "sources": {
            "medium_csv_sha256": sha256_file(args.medium_csv),
            "low_repeat_csv_sha256": sha256_file(args.low_repeat_csv),
        },
        "note": "GPU-notebook result (Kaggle); not reproduced by make on CPU.",
    }
    if args.run_info:
        info = json.loads(Path(args.run_info).read_text())
        result["run_info"] = {k: info[k] for k in info if k != "passes"}

    out = PROJECT_ROOT / cfg["reports_dir"]
    (out / "effort_pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "EFFORT_PILOT.md").write_text(report(result))
    print(json.dumps(result["decision"], indent=2))


def report(r: dict) -> str:
    def ci(d: dict) -> str:
        return f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"

    lines = [
        "# M4b reasoning-effort pilot: gpt-oss-safeguard-20b, medium vs low",
        "",
        "Generated by `scripts/analyze_effort_pilot.py` from the Kaggle pilot notebook "
        "(`notebooks/m4b_gpt_oss_safeguard_effort_pilot_kaggle.ipynb`). **GPU-notebook result**: "
        "`make` on CPU does not reproduce it. Decision rule fixed before the run: D-021.",
        "",
        f"Items: {r['n_items']} (random sample of the random split's train and validation items), "
        f"share transphobic {r['positive_rate']:.3f}. Decision = level ≥ 1 against the TIDEs label. "
        f"Items excluded because a request failed (timeout or server error): "
        f"{r['excluded_failed_requests']['items_excluded']}.",
        "",
        "| Run | Recall | FPR | Balanced accuracy | Flag rate | Mean s/item per GPU | Mean reasoning chars |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in RUNS:
        p = r["per_run"][name]
        lines.append(
            f"| {RUN_LABELS[name]} | {p['recall']:.3f} | {p['fpr']:.3f} | {p['balanced_accuracy']:.3f} | "
            f"{p['flag_rate']:.3f} | {p.get('seconds_per_item_mean', '–')} | {p.get('reasoning_chars_mean', '–')} |"
        )
    n, e, f = (
        r["run_to_run_low_repeat_minus_low_full"],
        r["effort_effect_medium_minus_low_repeat"],
        r["medium_minus_low_full"],
    )
    lines += [
        "",
        "## Paired differences (95% bootstrap CI; McNemar on items where exactly one run is correct)",
        "",
        "| Comparison | Recall | FPR | Balanced accuracy | Decisions identical | McNemar p |",
        "|---|---|---|---|---|---|",
    ]
    for title, d in [
        ("Run-to-run: low (repeat) − low (full run)", n),
        ("**Effort: medium − low (repeat)**", e),
        ("medium − low (full run)", f),
    ]:
        lines.append(
            f"| {title} | {ci(d['recall'])} | {ci(d['fpr'])} | {ci(d['balanced_accuracy'])} | "
            f"{d['decision_agreement']:.3f} | {d['mcnemar']['p_value']:.3g} |"
        )
    la = r["level_agreement"]
    lines += [
        "",
        "## Level agreement (AT0–AT3)",
        "",
        "| Pair | Exact | Within one level | Quadratic weighted kappa |",
        "|---|---|---|---|",
    ]
    for title, key in [
        ("low (repeat) vs low (full run)", "low_repeat_vs_low_full"),
        ("medium vs low (repeat)", "medium_vs_low_repeat"),
    ]:
        a = la[key]
        lines.append(
            f"| {title} | {a['exact_agreement']:.3f} | {a['within_one_level']:.3f} | "
            f"{a['quadratic_weighted_kappa']:.3f} |"
        )
    sec = r["secondary_effort_effect_parsed_answers_only"]
    lines += [
        "",
        f"Secondary (not used for the decision): medium − low (repeat) on the {sec['n_items']} items that both "
        f"passes answered in the expected format: balanced accuracy {ci(sec['balanced_accuracy'])}, "
        f"recall {ci(sec['recall'])}, FPR {ci(sec['fpr'])}.",
    ]
    for name in ("medium", "low_repeat"):
        p = r["per_run"][name]
        if "unparsed_by_done_reason" in p:
            lines.append(
                f"Unparsed answers, {RUN_LABELS[name]}: {p['unparsed_counted_as_level_0']} "
                f"(by stop reason: {p['unparsed_by_done_reason']}; 'length' = cut off at the length limit); "
                f"mean tokens generated {p['eval_tokens_mean']}."
            )
    d = r["decision"]
    lines += [
        "",
        "## Decision (rule from D-021)",
        "",
        f"- Balanced-accuracy gain of medium over low (repeat): {d['balanced_accuracy_gain']:+.3f}, "
        f"95% CI [{d['gain_ci'][0]:+.3f}, {d['gain_ci'][1]:+.3f}]; CI above zero: "
        f"{'yes' if d['gain_ci_above_zero'] else 'no'}.",
        f"- Run-to-run change (|low repeat − low full run|): {d['run_to_run_change']:.3f}; gain larger: "
        f"{'yes' if d['gain_above_run_to_run_change'] else 'no'}.",
        f"- Medium takes {r['time_ratio_medium_over_low_repeat']}× the time per item of low.",
        f"- **{'Adopt medium effort' if d['adopt_medium'] else 'Keep low effort'}** as the reference setting "
        "for M5 and M6. The cost-quality trade-off is revisited in M7.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
