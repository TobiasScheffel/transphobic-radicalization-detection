"""Evaluate saved predictions with the full protocol and write the M2 report.

Usage: python scripts/evaluate.py [--config configs/m2.yaml]

Reads data/predictions/m2/<scheme>/<model>.csv and writes reports/m2/metrics.json,
reports/m2/REPORT.md and reports/m2/figures/*.png. Error-analysis candidates (with
text) go to data/analysis/ only and are never committed.
"""

from __future__ import annotations

import argparse
import json
from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hate_detection.config import PROJECT_ROOT, load_config, set_seed  # noqa: E402
from hate_detection.label_shift import PlattCalibrator, em_prior_estimate  # noqa: E402
from hate_detection.metrics import (  # noqa: E402
    bootstrap_ci,
    brier,
    confusion_at,
    expected_calibration_error,
    graded_level_table,
    paired_bootstrap,
    pr_auc,
    precision_at_k,
    recall_at_fpr,
    reliability_bins,
    roc_auc,
    threshold_at_fpr,
    wilson_interval,
)

SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # reference palette slots 1-4
LABELS = {
    "trivial": "Trivial (prior)",
    "metadata": "Metadata only (reference)",
    "lexicon_curated": "Lexicon: curated",
    "lexicon_hurtlex": "Lexicon: HurtLex",
    "tfidf_lr": "TF-IDF + LogReg",
    "tfidf_lr_reweighted": "TF-IDF + LogReg, platform-reweighted",
}
# Report settings; M2 values are the defaults so that configs/m2.yaml reproduces its report.
DEFAULT_REPORT = {
    "title": "# M2 baselines: results",
    "make_target": "make evaluate",
    "primary_model": "tfidf_lr",
    "pair": ["tfidf_lr", "tfidf_lr_reweighted"],
    "pair_title": "TF-IDF + LogReg vs platform-reweighted",
    "pair_suffix": "reweighted",
    "per_platform_models": ["metadata", "tfidf_lr", "tfidf_lr_reweighted"],
    "label_shift_models": ["tfidf_lr", "tfidf_lr_reweighted"],
    "slice_models": ["lexicon_curated", "lexicon_hurtlex", "tfidf_lr", "tfidf_lr_reweighted"],
    "lopo_figure_models": ["lexicon_curated", "lexicon_hurtlex", "tfidf_lr", "tfidf_lr_reweighted"],
    "error_candidates_file": "m2_error_candidates.csv",
}
PLATFORM_OF = {
    "lopo_reddit": "Reddit",
    "lopo_truth_social": "Truth Social",
    "lopo_tumblr": "Tumblr",
    "lopo_youtube": "Youtube",
}


def drop_missing_optional(cfg: dict, rc: dict) -> list[str]:
    """Remove optional models whose predictions are absent (e.g. GPU-notebook results
    that have not been imported) from the config, so the report runs without them."""
    skipped = []
    for m, spec in list(cfg["models"].items()):
        pred_dir = (spec or {}).get("predictions_dir", cfg["predictions_dir"])
        if (spec or {}).get("optional") and not (
            PROJECT_ROOT / pred_dir / "random" / f"{m}.csv"
        ).exists():
            skipped.append(m)
            del cfg["models"][m]
    if not skipped:
        return skipped
    ev = cfg["evaluation"]
    ev["comparisons"] = [c for c in ev["comparisons"] if not set(c) & set(skipped)]
    if "error_overlap" in ev:
        ev["error_overlap"]["models"] = [
            m for m in ev["error_overlap"]["models"] if m not in skipped
        ]
    if "graded_levels" in ev:
        for m in skipped:
            ev["graded_levels"]["models"].pop(m, None)
    for key in ("per_platform_models", "label_shift_models", "slice_models", "lopo_figure_models"):
        rc[key] = [m for m in rc[key] if m not in skipped]
    if rc["primary_model"] in skipped or set(rc["pair"]) & set(skipped):
        raise ValueError("The primary model and the report pair cannot be optional.")
    return skipped


def load_predictions(cfg: dict, data_cfg: dict, scheme: str, model: str) -> pd.DataFrame:
    df = pd.read_csv(PROJECT_ROOT / data_cfg["paths"]["processed"] / "tides.csv", dtype={"id": str})
    pred_dir = cfg["models"][model].get("predictions_dir", cfg["predictions_dir"])
    preds = pd.read_csv(PROJECT_ROOT / pred_dir / scheme / f"{model}.csv", dtype={"id": str})
    return preds.merge(df, on="id", validate="one_to_one")


def evaluate_one(pred: pd.DataFrame, ev: dict, seed: int) -> tuple[dict, np.ndarray, float]:
    val, test = pred[pred["split"] == "val"], pred[pred["split"] == "test"]
    yv, sv = val["label"].to_numpy(), val["score"].to_numpy()
    yt, st = test["label"].to_numpy(), test["score"].to_numpy()
    boot = partial(bootstrap_ci, n_boot=ev["n_boot"], alpha=ev["alpha"], seed=seed)

    calibrator = PlattCalibrator().fit(sv, yv)
    pt = calibrator.predict(st)
    thr = threshold_at_fpr(yv, sv, ev["operating_fpr"])
    result = {
        "n_test": int(len(yt)),
        "test_positive_rate": float(yt.mean()),
        "pr_auc": boot(pr_auc, yt, st),
        "roc_auc": boot(roc_auc, yt, st),
        "recall_at_fpr": {
            str(t): boot(partial(recall_at_fpr, max_fpr=t), yt, st) for t in ev["fpr_targets"]
        },
        "precision_at_k": {str(k): precision_at_k(yt, st, k) for k in ev["precision_at_k"]},
        "calibrated": {
            "brier": brier(yt, pt),
            "ece": expected_calibration_error(yt, pt, ev["calibration_bins"]),
        },
        "operating_point": {
            "target_val_fpr": ev["operating_fpr"],
            "threshold": thr,
            "val": confusion_at(yv, sv, thr),
            "test": confusion_at(yt, st, thr),
        },
    }
    return result, pt, thr


def label_shift_analysis(pred: pd.DataFrame) -> dict:
    """Compare ways of estimating the held-out platform's positive rate without its labels."""
    val, test = pred[pred["split"] == "val"], pred[pred["split"] == "test"]
    yt = test["label"].to_numpy()
    calibrator = PlattCalibrator().fit(val["score"].to_numpy(), val["label"].to_numpy())
    pt = calibrator.predict(test["score"].to_numpy())
    val_prior = float(val["label"].mean())
    em_prior, adjusted, iterations = em_prior_estimate(pt, val_prior)
    return {
        "val_positive_rate": val_prior,
        "true_test_positive_rate": float(yt.mean()),
        "estimate_mean_probability": float(pt.mean()),
        "estimate_classify_and_count": float((pt > 0.5).mean()),
        "estimate_em": em_prior,
        "em_iterations": iterations,
        "brier_before": brier(yt, pt),
        "brier_after_em": brier(yt, adjusted),
        "ece_before": expected_calibration_error(yt, pt),
        "ece_after_em": expected_calibration_error(yt, adjusted),
        "accuracy_at_0.5_before": float(((pt > 0.5) == yt).mean()),
        "accuracy_at_0.5_after_em": float(((adjusted > 0.5) == yt).mean()),
    }


def per_platform(pred: pd.DataFrame, thr: float, pt: np.ndarray) -> list[dict]:
    test = pred[pred["split"] == "test"].assign(p=pt)
    rows = []
    for platform, g in test.groupby("platform"):
        c = confusion_at(g["label"].to_numpy(), g["score"].to_numpy(), thr)
        rows.append(
            {
                "platform": platform,
                "n": len(g),
                "positive_rate": float(g["label"].mean()),
                "recall": c["recall"],
                "fpr": c["fpr"],
                "mean_p_negatives": float(g.loc[g["label"] == 0, "p"].mean()),
                "mean_p_positives": float(g.loc[g["label"] == 1, "p"].mean())
                if (g["label"] == 1).any()
                else float("nan"),
            }
        )
    return rows


def slice_fpr(pred: pd.DataFrame, thr: float, slice_cfg: dict, alpha: float) -> dict:
    """False-positive rate on non-transphobic items: trans-community slice vs the rest."""
    test = pred[(pred["split"] == "test") & (pred["label"] == 0)]
    in_slice = (test["platform"] == slice_cfg["platform"]) & test["community"].isin(
        slice_cfg["communities"]
    )
    same_platform_rest = (test["platform"] == slice_cfg["platform"]) & ~in_slice
    out = {}
    for name, mask in {
        "trans_community_slice": in_slice,
        "same_platform_other_communities": same_platform_rest,
        "all_test_negatives": pd.Series(True, index=test.index),
    }.items():
        flagged = int((test.loc[mask, "score"] > thr).sum())
        n = int(mask.sum())
        low, high = wilson_interval(flagged, n, alpha)
        out[name] = {
            "n_negatives": n,
            "false_positives": flagged,
            "fpr": flagged / n if n else float("nan"),
            "ci_low": low,
            "ci_high": high,
        }
    return out


def error_overlap(
    preds: dict, res: dict, scheme: str, reference: str, models: list[str], top_n: int
) -> dict:
    """Do other models fix the reference model's worst errors on the same test items?

    Takes the reference model's top-n false positives (highest-scored negatives) and
    top-n false negatives (lowest-scored positives) and reports, for each model, how
    many of them it flags at its own operating threshold.
    """
    ref = preds[reference][preds[reference]["split"] == "test"]
    fp_ids = ref[ref["label"] == 0].nlargest(top_n, "score")["id"]
    fn_ids = ref[ref["label"] == 1].nsmallest(top_n, "score")["id"]
    out = {"reference": reference, "top_n": top_n, "models": {}}
    for m in models:
        test = preds[m][preds[m]["split"] == "test"].set_index("id")
        thr = res["schemes"][scheme][m]["operating_point"]["threshold"]
        out["models"][m] = {
            "reference_fps_still_flagged": int((test.loc[fp_ids, "score"] > thr).sum()),
            "reference_fns_now_flagged": int((test.loc[fn_ids, "score"] > thr).sum()),
        }
    return out


def seed_summary(res: dict, groups: dict[str, list[str]]) -> dict:
    """Mean, min and max of key metrics across runs that differ only in their random seed."""
    out = {}
    for group, members in groups.items():
        metrics = {
            "pr_auc_in_distribution": [
                res["schemes"]["random"][m]["pr_auc"]["value"] for m in members
            ],
            "roc_auc_in_distribution": [
                res["schemes"]["random"][m]["roc_auc"]["value"] for m in members
            ],
            "lopo_roc_auc_mean": [res["lopo_summary"][m]["roc_auc_mean"] for m in members],
            "lopo_roc_auc_worst": [res["lopo_summary"][m]["roc_auc_worst"] for m in members],
            "lopo_recall_at_fpr_0.05_mean": [
                res["lopo_summary"][m]["recall_at_fpr_0.05_mean"] for m in members
            ],
        }
        out[group] = {
            "members": members,
            **{
                k: {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}
                for k, v in metrics.items()
            },
        }
    return out


# ---------------------------------------------------------------- figures


def graded_levels(data_cfg: dict, gl_cfg: dict, alpha: float) -> dict:
    """Level-vs-label tables for graded (policy) classifiers over all items.

    The models are zero-shot (never trained on TIDEs), so all items can be used. A
    levels file holds either a ``level`` column (missing = unparsed answer, counted as
    level 0 and reported) or log-probabilities ``logp_*`` (level = argmax).
    """
    items = pd.read_csv(
        PROJECT_ROOT / data_cfg["paths"]["processed"] / "tides.csv", dtype={"id": str}
    )[["id", "label", "platform"]]
    out = {}
    for m, spec in gl_cfg["models"].items():
        lv = pd.read_csv(PROJECT_ROOT / spec["file"], dtype={"id": str})
        if "level" in lv.columns:
            unparsed = int(lv["level"].isna().sum())
            lv["level_used"] = lv["level"].fillna(0).astype(int)
        else:
            unparsed = 0
            lv["level_used"] = (
                lv[[c for c in lv.columns if c.startswith("logp_")]].to_numpy().argmax(1)
            )
        merged = items.merge(lv[["id", "level_used"]], on="id", validate="one_to_one")
        table = graded_level_table(
            merged["level_used"].to_numpy(), merged["label"].to_numpy(), spec["n_levels"], alpha
        )
        dist = pd.crosstab(merged["platform"], merged["level_used"], normalize="index")
        dist = dist.reindex(columns=range(spec["n_levels"]), fill_value=0.0)
        table.update(
            {
                "items": int(len(merged)),
                "unparsed_counted_as_level_0": unparsed,
                "level_share_by_platform": {
                    p: {str(k): float(v) for k, v in row.items()} for p, row in dist.iterrows()
                },
                "positive_rate_by_platform": merged.groupby("platform")["label"].mean().to_dict(),
            }
        )
        out[m] = table
    return out


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)


def plot_lopo(summary: dict, models: list[str], path) -> None:
    platforms = list(PLATFORM_OF.values())
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=200, facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    height = 0.8 / len(models)
    for i, model in enumerate(models):
        values = [summary[model]["per_platform"][p]["recall_at_fpr_0.05"] for p in platforms]
        y = np.arange(len(platforms)) + (i - (len(models) - 1) / 2) * height
        ax.barh(
            y,
            values,
            height=height,
            color=SERIES[i],
            edgecolor=SURFACE,
            linewidth=2,
            label=LABELS[model],
        )
        for yi, v in zip(y, values, strict=True):
            ax.text(v + 0.01, yi, f"{v:.0%}", va="center", ha="left", color=TEXT_2, fontsize=7)
    ax.set_yticks(np.arange(len(platforms)), [f"{p} held out" for p in platforms], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Recall at 5% false-positive rate (test platform)", color=TEXT_2, fontsize=9)
    ax.set_title(
        "Leave-one-platform-out: recall on an unseen platform", loc="left", color=TEXT, fontsize=11
    )
    ax.legend(
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_2,
        loc="lower center",
        bbox_to_anchor=(0.45, -0.42),
        ncol=2,
    )
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_reliability(bins: list[dict], title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=200, facecolor=SURFACE)
    _style(ax)
    ax.grid(color=GRID, linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle="--", label="Perfect calibration")
    x = [b["mean_predicted"] for b in bins]
    y = [b["observed_rate"] for b in bins]
    ax.plot(
        x,
        y,
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=5,
        markeredgecolor=SURFACE,
        label="Model (Platt-scaled)",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Observed share transphobic", color=TEXT_2, fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper left")
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_prior_estimates(shift: dict, model: str, path) -> None:
    platforms = list(PLATFORM_OF.items())
    series = [
        ("true_test_positive_rate", "True rate"),
        ("estimate_mean_probability", "Naive: mean probability"),
        ("estimate_em", "EM estimate (Saerens et al.)"),
    ]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200, facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for i, (key, label) in enumerate(series):
        values = [shift[scheme][model][key] for scheme, _ in platforms]
        offsets = np.arange(len(platforms)) + (i - 1) * 0.18
        marker = ["D", "o", "s"][i]
        ax.scatter(
            values,
            offsets,
            s=48,
            color=SERIES[i],
            marker=marker,
            edgecolors=SURFACE,
            linewidths=2,
            label=label,
            zorder=3,
        )
    ax.set_yticks(np.arange(len(platforms)), [f"{p} held out" for _, p in platforms], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share transphobic on the held-out platform", color=TEXT_2, fontsize=9)
    ax.set_title(
        f"Estimating an unseen platform's rate without labels ({LABELS[model]})",
        loc="left",
        color=TEXT,
        fontsize=11,
    )
    ax.legend(
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.45),
        ncol=3,
    )
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- report


def fmt_ci(m: dict) -> str:
    return f"{m['value']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"


def build_report(res: dict, cfg: dict, rc: dict, config_path: str) -> str:
    ev = cfg["evaluation"]
    primary = rc["primary_model"]
    pa, pb = rc["pair"]
    suffix = rc["pair_suffix"]
    models = list(cfg["models"])
    r = res["schemes"]["random"]
    lines = [
        rc["title"],
        "",
        f"Generated by `{rc['make_target']}` from `{config_path}` (seed {cfg['seed']}). All numbers come from that run; "
        f"95% bootstrap confidence intervals ({ev['n_boot']} resamples) in brackets. Models read **text only**, "
        "except the metadata reference model.",
        *(
            [
                "",
                "**Skipped** (optional, predictions not present): "
                + ", ".join(LABELS[m] for m in res["skipped_optional_models"])
                + ".",
            ]
            if res.get("skipped_optional_models")
            else []
        ),
        "",
        "## 1. In-distribution test set (grouped random split)",
        f"Test items: {r[primary]['n_test']}, share transphobic {r[primary]['test_positive_rate']:.3f}. "
        "Recall@FPR is threshold-free (best point on the test ROC curve); the operating point uses a threshold "
        f"chosen on validation for ≤{ev['operating_fpr']:.0%} FPR.",
        "",
        "| Model | PR-AUC | ROC-AUC | Recall @1% FPR | Recall @5% FPR | P@100 | Operating: test recall / FPR | Brier | ECE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in models:
        x = r[m]
        op = x["operating_point"]["test"]
        lines.append(
            f"| {LABELS[m]} | {fmt_ci(x['pr_auc'])} | {fmt_ci(x['roc_auc'])} | "
            f"{fmt_ci(x['recall_at_fpr']['0.01'])} | {fmt_ci(x['recall_at_fpr']['0.05'])} | "
            f"{x['precision_at_k']['100']:.2f} | {op['recall']:.3f} / {op['fpr']:.3f} | "
            f"{x['calibrated']['brier']:.3f} | {x['calibrated']['ece']:.3f} |"
        )
    lines += ["", f"![Reliability diagram](figures/reliability_{primary}_random.png)", ""]

    lines += [
        "### Paired comparisons (test PR-AUC, same bootstrap resamples)",
        "",
        "| Scheme | A vs B | Difference A − B | 95% CI | Share of resamples where A is not better |",
        "|---|---|---|---|---|",
    ]
    for scheme, comps in res["comparisons"].items():
        for c in comps:
            lines.append(
                f"| {scheme} | {LABELS[c['a']]} vs {LABELS[c['b']]} | {c['difference']:+.3f} | "
                f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {c['share_not_better']:.3f} |"
            )

    lines += [
        "",
        "## 2. Unseen platforms (leave-one-platform-out)",
        "ROC-AUC and recall@FPR do not depend on the positive rate, so they are comparable across platforms; "
        "PR-AUC is shown as lift over the platform's positive rate. Mean and **worst** platform across the four rotations.",
        "",
        "| Model | ROC-AUC mean | ROC-AUC worst | Recall @5% FPR mean | Recall @5% FPR worst | PR-AUC lift mean |",
        "|---|---|---|---|---|---|",
    ]
    for m in models:
        s = res["lopo_summary"][m]
        lines.append(
            f"| {LABELS[m]} | {s['roc_auc_mean']:.3f} | {s['roc_auc_worst']:.3f} ({s['roc_auc_worst_platform']}) | "
            f"{s['recall_at_fpr_0.05_mean']:.3f} | {s['recall_at_fpr_0.05_worst']:.3f} ({s['recall_worst_platform']}) | "
            f"{s['pr_auc_lift_mean']:.2f}× |"
        )
    lines += [
        "",
        "![LOPO recall](figures/lopo_recall_at_5pct_fpr.png)",
        "",
        f"Per platform ({rc['pair_title']}):",
        "",
        f"| Held-out platform | Positive rate | ROC-AUC | ROC-AUC {suffix} | Recall @5% FPR | Recall @5% FPR {suffix} | Operating test FPR | Operating test FPR {suffix} |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for scheme, platform in PLATFORM_OF.items():
        a, b = res["schemes"][scheme][pa], res["schemes"][scheme][pb]
        lines.append(
            f"| {platform} | {a['test_positive_rate']:.3f} | {a['roc_auc']['value']:.3f} | {b['roc_auc']['value']:.3f} | "
            f"{a['recall_at_fpr']['0.05']['value']:.3f} | {b['recall_at_fpr']['0.05']['value']:.3f} | "
            f"{a['operating_point']['test']['fpr']:.3f} | {b['operating_point']['test']['fpr']:.3f} |"
        )

    lines += [
        "",
        "## 3. Platform shortcut check (random split, operating threshold)",
        "If a model has learned the platform, non-transphobic items from high-rate platforms get higher scores "
        "and a higher false-positive rate.",
        "",
        "| Model | Platform | Test items | Positive rate | Recall | FPR | Mean prob. (negatives) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in rc["per_platform_models"]:
        for row in res["schemes"]["random"][m]["per_platform"]:
            lines.append(
                f"| {LABELS[m]} | {row['platform']} | {row['n']} | {row['positive_rate']:.3f} | "
                f"{row['recall']:.3f} | {row['fpr']:.3f} | {row['mean_p_negatives']:.3f} |"
            )

    lines += [
        "",
        "## 4. Label shift: estimating an unseen platform's rate without labels",
        "Scores are Platt-scaled on validation (rate = validation rate), then the EM procedure of Saerens et al. (2002) "
        f"re-estimates the held-out platform's rate from its unlabeled scores. {LABELS[primary]}.",
        "",
        "| Held-out platform | Val rate | True rate | Naive (mean prob.) | Classify & count | EM | Brier before → after | Accuracy@0.5 before → after |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for scheme, platform in PLATFORM_OF.items():
        s = res["label_shift"][scheme][primary]
        lines.append(
            f"| {platform} | {s['val_positive_rate']:.3f} | {s['true_test_positive_rate']:.3f} | "
            f"{s['estimate_mean_probability']:.3f} | {s['estimate_classify_and_count']:.3f} | {s['estimate_em']:.3f} | "
            f"{s['brier_before']:.3f} → {s['brier_after_em']:.3f} | "
            f"{s['accuracy_at_0.5_before']:.3f} → {s['accuracy_at_0.5_after_em']:.3f} |"
        )
    lines += ["", "![Prior estimates](figures/label_shift_prior_estimates.png)", ""]

    lines += [
        "## 5. Over-enforcement on trans community spaces",
        "False-positive rate on **non-transphobic** test items at the operating threshold "
        f"(Wilson 95% CI). Slice = Reddit communities run by and for trans people ({len(ev['trans_community_slice']['communities'])} subreddits; see config).",
        "",
        "| Scheme | Model | Slice FPR | Other Reddit FPR | All test negatives FPR |",
        "|---|---|---|---|---|",
    ]
    for scheme in ("random", "lopo_reddit"):
        for m in rc["slice_models"]:
            sl = res["schemes"][scheme][m]["slice_fpr"]

            def cell(d):
                return (
                    f"{d['fpr']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}] (n={d['n_negatives']})"
                )

            lines.append(
                f"| {scheme} | {LABELS[m]} | {cell(sl['trans_community_slice'])} | "
                f"{cell(sl['same_platform_other_communities'])} | {cell(sl['all_test_negatives'])} |"
            )
    if "error_overlap" in res:
        eo = res["error_overlap"]
        lines += [
            "",
            "## 6. Do the new models fix the baseline's worst errors?",
            f"The {eo['top_n']} highest-scored non-transphobic and {eo['top_n']} lowest-scored transphobic test items of "
            f"**{LABELS[eo['reference']]}** (random split; the items reviewed by hand in `reports/m2/ERROR_ANALYSIS.md`). "
            "Each model is applied at its own operating threshold.",
            "",
            f"| Model | Reference false positives still flagged (of {eo['top_n']}) | Reference false negatives now caught (of {eo['top_n']}) |",
            "|---|---|---|",
        ]
        for m, v in eo["models"].items():
            lines.append(
                f"| {LABELS[m]} | {v['reference_fps_still_flagged']} | {v['reference_fns_now_flagged']} |"
            )
    if "seed_summary" in res:
        lines += [
            "",
            "## 7. Seed variation",
            "Runs that differ only in the random seed (initialization of the classification head and batch order). "
            "Mean [min, max] across seeds.",
            "",
            "| Model | Seeds | PR-AUC in-distribution | ROC-AUC in-distribution | ROC-AUC unseen platform (mean) | ROC-AUC unseen platform (worst) | Recall @5% FPR unseen platform (mean) |",
            "|---|---|---|---|---|---|---|",
        ]

        def mm(d: dict) -> str:
            return f"{d['mean']:.3f} [{d['min']:.3f}, {d['max']:.3f}]"

        for g, v in res["seed_summary"].items():
            lines.append(
                f"| {LABELS[g]} | {len(v['members'])} | {mm(v['pr_auc_in_distribution'])} | {mm(v['roc_auc_in_distribution'])} | "
                f"{mm(v['lopo_roc_auc_mean'])} | {mm(v['lopo_roc_auc_worst'])} | {mm(v['lopo_recall_at_fpr_0.05_mean'])} |"
            )
    if "graded_levels" in res:
        lines += [
            "",
            f"## {7 + ('seed_summary' in res)}. Graded levels vs binary labels",
            "Policy levels AT0–AT3 (`configs/policies/anti_trans_hate_v1.md`) against the TIDEs binary label, over "
            "**all items** (the models are zero-shot, so no item was seen in training). The level is the model's "
            "most likely answer. TIDEs has no graded labels, so this checks only that higher levels mean "
            "more transphobic items, not that the grading is right.",
        ]
        for m, g in res["graded_levels"].items():
            f = g["flag_level_ge_1"]
            lines += [
                "",
                f"**{LABELS[m]}** ({g['items']} items"
                + (
                    f", {g['unparsed_counted_as_level_0']} unparsed answers counted as level 0"
                    if g["unparsed_counted_as_level_0"]
                    else ""
                )
                + f'). Own decision "level ≥ 1" without threshold tuning: recall {f["recall"]:.3f}, '
                f"FPR {f['fpr']:.3f}, flags {f['flagged_share']:.1%} of items.",
                "",
                "| Level | Items | Share transphobic (95% CI) |",
                "|---|---|---|",
            ]
            for k, v in g["per_level"].items():
                share = (
                    f"{v['share_positive']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]"
                    if v["n"]
                    else "–"
                )
                lines.append(f"| AT{k} | {v['n']} | {share} |")
            levels = list(next(iter(g["level_share_by_platform"].values())))
            lines += [
                "",
                "| Platform | Positive rate | " + " | ".join(f"Share AT{k}" for k in levels) + " |",
                "|---|---|" + "---|" * len(levels),
            ]
            for p, row in g["level_share_by_platform"].items():
                lines.append(
                    f"| {p} | {g['positive_rate_by_platform'][p]:.3f} | "
                    + " | ".join(f"{row[k]:.2f}" for k in levels)
                    + " |"
                )
    lines += [
        "",
        "## References",
        "Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori "
        "probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41. https://doi.org/10.1162/089976602753284446",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/m2.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    ev = cfg["evaluation"]
    seed = cfg["seed"]
    set_seed(seed)
    out = PROJECT_ROOT / cfg["reports_dir"]
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rc = {**DEFAULT_REPORT, **cfg.get("report", {})}
    LABELS.update(
        {m: spec["label"] for m, spec in cfg["models"].items() if spec and "label" in spec}
    )
    skipped = drop_missing_optional(cfg, rc)
    models = list(cfg["models"])
    for m in skipped:
        print(f"skipping optional model {m}: no predictions (see its import script)")

    res: dict = {"schemes": {}, "label_shift": {}, "comparisons": {}, "lopo_summary": {}}
    if skipped:
        res["skipped_optional_models"] = skipped
    for scheme in cfg["split_schemes"]:
        res["schemes"][scheme] = {}
        preds = {m: load_predictions(cfg, data_cfg, scheme, m) for m in models}
        for m in models:
            result, pt, thr = evaluate_one(preds[m], ev, seed)
            result["slice_fpr"] = slice_fpr(preds[m], thr, ev["trans_community_slice"], ev["alpha"])
            if scheme == "random":
                result["per_platform"] = per_platform(preds[m], thr, pt)
                if m == rc["primary_model"]:
                    test = preds[m][preds[m]["split"] == "test"]
                    result["reliability_bins"] = reliability_bins(
                        test["label"].to_numpy(), pt, ev["calibration_bins"]
                    )
            res["schemes"][scheme][m] = result
            if scheme in PLATFORM_OF and m in rc["label_shift_models"]:
                res["label_shift"].setdefault(scheme, {})[m] = label_shift_analysis(preds[m])
            print(f"{scheme:18s} {m:20s} PR-AUC {fmt_ci(result['pr_auc'])}")

        res["comparisons"][scheme] = []
        for a, b in ev["comparisons"]:
            ta = preds[a][preds[a]["split"] == "test"]
            tb = preds[b][preds[b]["split"] == "test"].set_index("id").loc[ta["id"]]
            comp = paired_bootstrap(
                pr_auc,
                ta["label"].to_numpy(),
                ta["score"].to_numpy(),
                tb["score"].to_numpy(),
                n_boot=ev["n_boot"],
                alpha=ev["alpha"],
                seed=seed,
            )
            res["comparisons"][scheme].append({"a": a, "b": b, **comp})

    for m in models:
        per = {}
        for scheme, platform in PLATFORM_OF.items():
            x = res["schemes"][scheme][m]
            per[platform] = {
                "roc_auc": x["roc_auc"]["value"],
                "pr_auc": x["pr_auc"]["value"],
                "positive_rate": x["test_positive_rate"],
                "pr_auc_lift": x["pr_auc"]["value"] / x["test_positive_rate"],
                "recall_at_fpr_0.05": x["recall_at_fpr"]["0.05"]["value"],
            }
        roc = {p: v["roc_auc"] for p, v in per.items()}
        rec = {p: v["recall_at_fpr_0.05"] for p, v in per.items()}
        res["lopo_summary"][m] = {
            "per_platform": per,
            "roc_auc_mean": float(np.mean(list(roc.values()))),
            "roc_auc_worst": min(roc.values()),
            "roc_auc_worst_platform": min(roc, key=roc.get),
            "recall_at_fpr_0.05_mean": float(np.mean(list(rec.values()))),
            "recall_at_fpr_0.05_worst": min(rec.values()),
            "recall_worst_platform": min(rec, key=rec.get),
            "pr_auc_lift_mean": float(np.mean([v["pr_auc_lift"] for v in per.values()])),
        }

    if "seed_groups" in ev:
        res["seed_summary"] = seed_summary(res, ev["seed_groups"])

    if "error_overlap" in ev:
        eo = ev["error_overlap"]
        preds = {m: load_predictions(cfg, data_cfg, eo["scheme"], m) for m in models}
        res["error_overlap"] = error_overlap(
            preds, res, eo["scheme"], eo["reference"], eo["models"], eo["top_n"]
        )

    if "graded_levels" in ev:
        res["graded_levels"] = graded_levels(data_cfg, ev["graded_levels"], ev["alpha"])

    (out / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    plot_lopo(
        res["lopo_summary"],
        rc["lopo_figure_models"],
        out / "figures" / "lopo_recall_at_5pct_fpr.png",
    )
    plot_reliability(
        res["schemes"]["random"][rc["primary_model"]]["reliability_bins"],
        f"Calibration on the test set ({LABELS[rc['primary_model']]})",
        out / "figures" / f"reliability_{rc['primary_model']}_random.png",
    )
    plot_prior_estimates(
        res["label_shift"], rc["primary_model"], out / "figures" / "label_shift_prior_estimates.png"
    )
    (out / "REPORT.md").write_text(build_report(res, cfg, rc, args.config))

    # Error-analysis candidates: contain text, so they stay in data/ (git-ignored).
    ea = ev["error_analysis"]
    pred = load_predictions(cfg, data_cfg, ea["scheme"], ea["model"])
    test = pred[pred["split"] == "test"]
    thr = res["schemes"][ea["scheme"]][ea["model"]]["operating_point"]["threshold"]
    fps = test[(test["label"] == 0)].nlargest(ea["top_n"], "score").assign(error="false_positive")
    fns = test[(test["label"] == 1)].nsmallest(ea["top_n"], "score").assign(error="false_negative")
    analysis = PROJECT_ROOT / "data" / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    pd.concat([fps, fns])[
        ["id", "error", "score", "platform", "post_type", "community", "text"]
    ].assign(above_threshold=lambda d: d["score"] > thr).to_csv(
        analysis / rc["error_candidates_file"], index=False
    )
    print(f"wrote {out.relative_to(PROJECT_ROOT)}/REPORT.md")


if __name__ == "__main__":
    main()
