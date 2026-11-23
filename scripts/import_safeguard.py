"""Import gpt-oss-safeguard levels from the Kaggle notebook as evaluation predictions.

Usage: python scripts/import_safeguard.py LEVELS_CSV [--config configs/m4.yaml]
       [--name gpt_oss_safeguard_20b] [--positive-levels 1 2 3]

For the VEEM run (D-022): --config configs/m4c.yaml --name gpt_oss_safeguard_20b_veem
--positive-levels 1 2 3, so that stage 4 (interventions) scores like 0.

LEVELS_CSV is gpt_oss_safeguard_20b_levels.csv downloaded from the Kaggle notebook.

The CSV holds item ids and policy levels 0-3 (no text). The level is used as an
ordinal score; items whose answer could not be parsed count as level 0 and are
reported. Writes data/predictions/m4/<scheme>/gpt_oss_safeguard_20b.csv, the
id/level table data/predictions/m4/all/gpt_oss_safeguard_20b.csv (for the graded-level
section of the report) and
reports/m4/safeguard_import.json. These are GPU-notebook results: `make` on CPU
does not reproduce them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hate_detection.config import PROJECT_ROOT, load_config
from hate_detection.io import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels_csv")
    parser.add_argument("--config", default="configs/m4.yaml")
    parser.add_argument("--name", default="gpt_oss_safeguard_20b")
    parser.add_argument(
        "--positive-levels",
        type=int,
        nargs="+",
        help="levels that count as transphobic (default: all >= 1)",
    )
    args = parser.parse_args()
    name = args.name
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])

    levels = pd.read_csv(args.levels_csv, dtype={"id": str})
    expected = {"id", "level", "parse_ok", "seconds"}
    if missing := expected - set(levels.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if levels["id"].duplicated().any():
        raise ValueError("Duplicate ids in the levels file.")
    levels["score"] = levels["level"].fillna(0).astype(int)
    if args.positive_levels:  # ordinal score on the positive levels; everything else scores 0
        levels.loc[~levels["score"].isin(args.positive_levels), "score"] = 0

    pred_dir = PROJECT_ROOT / cfg["predictions_dir"]
    (pred_dir / "all").mkdir(parents=True, exist_ok=True)
    levels[["id", "level"]].to_csv(pred_dir / "all" / f"{name}.csv", index=False)
    missing_ids = {}
    for scheme in cfg["split_schemes"]:
        split = pd.read_csv(
            PROJECT_ROOT / data_cfg["paths"]["splits"] / f"{scheme}.csv", dtype={"id": str}
        )
        rows = split[split["split"].isin(["val", "test"])]
        merged = rows.merge(levels[["id", "score"]], on="id", how="left")
        missing_ids[scheme] = int(merged["score"].isna().sum())
        if missing_ids[scheme]:
            print(f"{scheme}: {missing_ids[scheme]} val/test items have no level; scheme skipped")
            continue
        (pred_dir / scheme).mkdir(parents=True, exist_ok=True)
        merged[["id", "split", "score"]].to_csv(pred_dir / scheme / f"{name}.csv", index=False)

    report = {
        "source_file_sha256": sha256_file(args.levels_csv),
        "items": int(len(levels)),
        "parse_failures_counted_as_level_0": int((~levels["parse_ok"].astype(bool)).sum()),
        "level_counts": {
            str(k): int(v) for k, v in levels["level"].value_counts(dropna=False).items()
        },
        "seconds_per_item_mean": round(float(levels["seconds"].mean()), 3),
        "val_test_items_missing_by_scheme": missing_ids,
        "note": "GPU-notebook result (Kaggle); not reproduced by make on CPU.",
    }
    report_name = (
        "safeguard_import.json" if name == "gpt_oss_safeguard_20b" else f"{name}_import.json"
    )
    out = PROJECT_ROOT / cfg["reports_dir"] / report_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote predictions for {name}; source {Path(args.levels_csv).name}")


if __name__ == "__main__":
    main()
