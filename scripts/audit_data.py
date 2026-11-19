"""Exploratory analysis and leakage audit for TIDEs.

Usage: python scripts/audit_data.py [--config configs/data.yaml]

Reads data/processed/tides.csv (from prepare_data.py) and writes, under reports/m1/:
eda.json, leakage.json, figures/*.png and REPORT.md. Only aggregate numbers are
written; no post text leaves data/.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hate_detection.config import PROJECT_ROOT, load_config, set_seed  # noqa: E402
from hate_detection.leakage import (  # noqa: E402
    cramers_v,
    label_rate_by,
    metadata_only_scores,
    numeric_only_scores,
)

# Reference palette (validated light mode): slot 1 blue, slot 2 orange; text and surface tokens.
COLORS = {0: "#2a78d6", 1: "#eb6834"}
NAMES = {0: "Not transphobic", 1: "Transphobic"}
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)


def plot_label_share(rates: pd.DataFrame, path) -> None:
    rates = rates.sort_values("positive_rate")
    fig, ax = plt.subplots(figsize=(7, 3), dpi=200, facecolor=SURFACE)
    _style(ax)
    y = np.arange(len(rates))
    pos = rates["positive_rate"].to_numpy()
    ax.barh(y, pos, height=0.6, color=COLORS[1], edgecolor=SURFACE, linewidth=2)
    ax.barh(y, 1 - pos, left=pos, height=0.6, color=COLORS[0], edgecolor=SURFACE, linewidth=2)
    for yi, p, n in zip(y, pos, rates["n"], strict=True):
        ax.text(p / 2, yi, f"{p:.0%}", ha="center", va="center", color="white", fontsize=9)
        ax.text(1.01, yi, f"n={n}", ha="left", va="center", color=TEXT_2, fontsize=9)
    ax.set_yticks(y, rates.index, color=TEXT)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(
        "Share of items labeled transphobic, by platform", loc="left", color=TEXT, fontsize=11
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in (1, 0)]
    ax.legend(
        handles,
        [NAMES[1], NAMES[0]],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.38),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT_2,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_length_ecdf(df: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200, facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for label in (0, 1):
        words = np.sort(df.loc[df["label"] == label, "n_words"].clip(lower=1).to_numpy())
        ecdf = np.arange(1, len(words) + 1) / len(words)
        median = float(np.median(words))
        ax.step(
            words,
            ecdf,
            where="post",
            color=COLORS[label],
            linewidth=2,
            label=f"{NAMES[label]} (median {median:.0f} words)",
        )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Words per item (log scale)", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Cumulative share", color=TEXT_2, fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Text length by label", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def length_stats(series: pd.Series) -> dict:
    q = series.quantile([0.1, 0.5, 0.9])
    return {
        "p10": float(q[0.1]),
        "median": float(q[0.5]),
        "p90": float(q[0.9]),
        "max": int(series.max()),
    }


def table(rows: pd.DataFrame) -> list[dict]:
    out = rows.reset_index()
    return json.loads(out.to_json(orient="records"))


def md_table(records: list[dict], columns: list[tuple[str, str]]) -> str:
    head = "| " + " | ".join(title for _, title in columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    lines = [head, sep]
    for r in records:
        cells = []
        for key, _ in columns:
            v = r[key]
            if key.endswith("rate"):
                cells.append(f"{v:.1%}")
            elif key == "threshold":
                cells.append(f"{v:.2f}")
            elif isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = config["seed"]
    set_seed(seed)
    out = PROJECT_ROOT / config["paths"]["reports"]
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROJECT_ROOT / config["paths"]["processed"] / "tides.csv", dtype={"id": str})
    df["text"] = df["text"].fillna("")
    df["n_chars"] = df["text"].str.len()
    df["n_words"] = df["text"].str.split().str.len()
    df["log_words"] = np.log1p(df["n_words"])

    # ---- EDA -----------------------------------------------------------------
    by_platform = label_rate_by(df, "platform")
    by_type = label_rate_by(df, "post_type")
    by_community = label_rate_by(df, "community")
    eda = {
        "n_items": len(df),
        "label_counts": {
            NAMES[k]: int(v) for k, v in df["label"].value_counts().sort_index().items()
        },
        "missing": {
            "empty_text": int((df["text"].str.strip() == "").sum()),
            "community_missing": int((df["community"] == "<missing>").sum()),
        },
        "by_platform": table(by_platform),
        "by_post_type": table(by_type),
        "n_communities": int(df["community"].nunique()),
        "communities_with_at_least_30_items": table(by_community[by_community["n"] >= 30]),
        "words": {
            "overall": length_stats(df["n_words"]),
            "by_label": {NAMES[k]: length_stats(g["n_words"]) for k, g in df.groupby("label")},
            "by_platform": {p: length_stats(g["n_words"]) for p, g in df.groupby("platform")},
        },
    }

    # ---- Leakage -------------------------------------------------------------
    groups = df["group"].to_numpy()
    meta_sets = {
        "platform": ["platform"],
        "post_type": ["post_type"],
        "community": ["community"],
        "platform + post_type": ["platform", "post_type"],
        "platform + post_type + community": ["platform", "post_type", "community"],
    }
    splits = json.loads((out / "splits.json").read_text())["splits"]
    leakage = {
        "cramers_v": {
            c: cramers_v(df[c], df["label"]) for c in ("platform", "post_type", "community")
        },
        "metadata_only_cv": {
            name: metadata_only_scores(df, cols, groups, seed=seed)
            for name, cols in meta_sets.items()
        },
        "text_length_only_cv": numeric_only_scores(df, ["log_words"], groups, seed=seed),
        "groups_crossing_splits": {name: s["groups_crossing_splits"] for name, s in splits.items()},
        "cv": "5-fold StratifiedGroupKFold, groups = duplicate clusters, logistic regression",
    }

    (out / "eda.json").write_text(json.dumps(eda, indent=2) + "\n")
    (out / "leakage.json").write_text(json.dumps(leakage, indent=2) + "\n")
    plot_label_share(by_platform, figures / "label_share_by_platform.png")
    plot_length_ecdf(df, figures / "text_length_by_label.png")

    # ---- Report --------------------------------------------------------------
    dedup = json.loads((out / "dedup.json").read_text())
    meta_rows = [
        {"features": name, **scores} for name, scores in leakage["metadata_only_cv"].items()
    ] + [{"features": "text length only", **leakage["text_length_only_cv"]}]
    split_rows = [
        {
            "split": name,
            **{f"{k}_n": v["n"] for k, v in s["totals"].items()},
            **{f"{k}_rate": v["positives"] / v["n"] for k, v in s["totals"].items()},
            "groups_crossing": s["groups_crossing_splits"],
        }
        for name, s in splits.items()
    ]
    for r in split_rows:
        r.setdefault("excluded_n", 0)
    report = f"""# M1 data audit: TIDEs

Generated by `make audit` from `configs/data.yaml` (seed {seed}). All numbers below come from that run.
Post texts are never shown.

## Dataset
- Items: {eda["n_items"]} — {eda["label_counts"]["Transphobic"]} transphobic, {eda["label_counts"]["Not transphobic"]} not transphobic.
- Empty texts: {eda["missing"]["empty_text"]}. Missing community: {eda["missing"]["community_missing"]}.
- Words per item: median {eda["words"]["overall"]["median"]:.0f}, 10th–90th percentile {eda["words"]["overall"]["p10"]:.0f}–{eda["words"]["overall"]["p90"]:.0f}.

![Label share by platform](figures/label_share_by_platform.png)

{md_table(eda["by_platform"], [("platform", "Platform"), ("n", "Items"), ("positives", "Transphobic"), ("positive_rate", "Share transphobic")])}

{md_table(eda["by_post_type"], [("post_type", "Post type"), ("n", "Items"), ("positives", "Transphobic"), ("positive_rate", "Share transphobic")])}

![Text length by label](figures/text_length_by_label.png)

## Duplicates
Character 3–5-gram TF-IDF, cosine similarity ≥ {dedup["threshold"]}, merged into clusters with union-find.

- Exact duplicate pairs (after normalization): {dedup["exact_duplicate_pairs"]}
- Near-duplicate pairs: {dedup["near_duplicate_pairs"]}
- Clusters with more than one item: {dedup["n_multi_item_clusters"]} ({dedup["n_items_in_multi_item_clusters"]} items; largest {dedup["largest_cluster_size"]})
- Of these, clusters whose items carry **different labels**: {dedup["multi_item_clusters_with_conflicting_labels"]}
- Clusters spanning more than one platform: {dedup["multi_item_clusters_spanning_platforms"]}

{md_table(dedup["sensitivity"], [("threshold", "Threshold"), ("near_duplicate_pairs", "Near-dup pairs"), ("n_multi_item_clusters", "Multi-item clusters"), ("n_items_in_multi_item_clusters", "Items in them")])}

## Leakage audit
How well can the label be predicted **without reading the text**? (5-fold grouped CV, logistic regression.)
For reference, a random scorer has ROC-AUC 0.5 and PR-AUC equal to the positive rate ({leakage["text_length_only_cv"]["positive_rate"]:.3f}).

{md_table(meta_rows, [("features", "Features"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")])}

Cramér's V with the label: platform {leakage["cramers_v"]["platform"]:.3f}, post type {leakage["cramers_v"]["post_type"]:.3f}, community {leakage["cramers_v"]["community"]:.3f}.

## Splits
`random` = grouped, stratified (platform × label) 70/15/15 split. `lopo_*` = leave-one-platform-out.
Groups crossing splits must be 0.

{md_table(split_rows, [("split", "Split scheme"), ("train_n", "Train"), ("val_n", "Val"), ("test_n", "Test"), ("excluded_n", "Excluded"), ("train_rate", "Train share transphobic"), ("test_rate", "Test share transphobic"), ("groups_crossing", "Groups crossing")])}
"""
    (out / "REPORT.md").write_text(report)
    print(f"wrote {out.relative_to(PROJECT_ROOT)}/REPORT.md")
    print(json.dumps(leakage, indent=2))


if __name__ == "__main__":
    main()
