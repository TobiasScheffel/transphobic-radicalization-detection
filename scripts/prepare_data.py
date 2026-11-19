"""Deduplicate TIDEs and build the grouped and leave-one-platform-out splits.

Usage: python scripts/prepare_data.py [--config configs/data.yaml]

Writes data/processed/tides.csv and data/splits/*.csv (ignored by git), plus
reports/m1/dedup.json and reports/m1/splits.json (committed, counts only).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from hate_detection.config import PROJECT_ROOT, load_config, set_seed
from hate_detection.data import load_tides
from hate_detection.dedup import duplicate_clusters
from hate_detection.splits import (
    grouped_stratified_split,
    groups_crossing_splits,
    leave_one_platform_out,
)


def split_counts(df: pd.DataFrame, split: np.ndarray) -> dict:
    counts = (
        df.assign(split=split)
        .groupby(["split", "platform"])["label"]
        .agg(n="size", positives="sum")
        .reset_index()
    )
    totals = df.assign(split=split).groupby("split")["label"].agg(n="size", positives="sum")
    return {
        "totals": {s: {k: int(v) for k, v in row.items()} for s, row in totals.iterrows()},
        "by_platform": counts.astype({"n": int, "positives": int}).to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = config["seed"]
    set_seed(seed)
    paths = {k: PROJECT_ROOT / v for k, v in config["paths"].items()}
    dd = config["dedup"]
    ngram = tuple(dd["ngram_range"])

    df = load_tides(paths["raw"] / "tides" / config["datasets"]["tides"]["filename"])

    # Duplicate clusters at the chosen threshold, plus a sensitivity table.
    groups, summary = duplicate_clusters(df["text"].tolist(), dd["near_duplicate_threshold"], ngram)
    df["group"] = groups
    per_group = df.groupby("group").agg(
        size=("label", "size"), labels=("label", "nunique"), platforms=("platform", "nunique")
    )
    multi = per_group[per_group["size"] > 1]
    summary.update(
        threshold=dd["near_duplicate_threshold"],
        ngram_range=list(ngram),
        multi_item_clusters_with_conflicting_labels=int((multi["labels"] > 1).sum()),
        multi_item_clusters_spanning_platforms=int((multi["platforms"] > 1).sum()),
    )
    sensitivity = []
    for t in dd["sensitivity_thresholds"]:
        _, s = duplicate_clusters(df["text"].tolist(), t, ngram)
        sensitivity.append(
            {
                "threshold": t,
                "near_duplicate_pairs": s["near_duplicate_pairs"],
                "n_multi_item_clusters": s["n_multi_item_clusters"],
                "n_items_in_multi_item_clusters": s["n_items_in_multi_item_clusters"],
            }
        )
    summary["sensitivity"] = sensitivity

    # Splits. Strata = platform x label keeps both balanced across splits.
    sp = config["splits"]
    strata = df["platform"] + "|" + df["label"].astype(str)
    split_reports = {}
    paths["splits"].mkdir(parents=True, exist_ok=True)

    random_split = grouped_stratified_split(
        strata, df["group"], sp["val_size"], sp["test_size"], sp["n_folds"], seed
    )
    df[["id"]].assign(split=random_split).to_csv(paths["splits"] / "random.csv", index=False)
    split_reports["random"] = split_counts(df, random_split) | {
        "groups_crossing_splits": groups_crossing_splits(df["group"], random_split)
    }

    for platform in sorted(df["platform"].unique()):
        lopo = leave_one_platform_out(
            df["platform"], strata, df["group"], platform, sp["lopo_val_size"], seed
        )
        name = f"lopo_{platform.lower().replace(' ', '_')}"
        df[["id"]].assign(split=lopo).to_csv(paths["splits"] / f"{name}.csv", index=False)
        split_reports[name] = split_counts(df, lopo) | {
            "groups_crossing_splits": groups_crossing_splits(df["group"], lopo)
        }

    paths["processed"].mkdir(parents=True, exist_ok=True)
    df.to_csv(paths["processed"] / "tides.csv", index=False)

    paths["reports"].mkdir(parents=True, exist_ok=True)
    (paths["reports"] / "dedup.json").write_text(json.dumps(summary, indent=2) + "\n")
    (paths["reports"] / "splits.json").write_text(
        json.dumps({"seed": seed, **sp, "splits": split_reports}, indent=2) + "\n"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "sensitivity"}, indent=2))
    for name, rep in split_reports.items():
        print(name, rep["totals"], "groups crossing:", rep["groups_crossing_splits"])


if __name__ == "__main__":
    main()
