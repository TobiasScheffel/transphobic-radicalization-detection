"""Build the golden-set sample and its offline annotation page (step A, D-024).

Usage: python scripts/build_golden.py [--config configs/golden.yaml]

Writes
- data/golden/sample_<version>.csv: sampled ids with text, stratum and weight (git-ignored)
- data/golden/annotate_golden_<version>.html: a self-contained page for labelling on a
  phone or laptop (contains post text, so it stays in data/ and is never published)
- reports/golden/sample_<version>.csv: ids, stratum, weight and order only (no text)
- reports/golden/design_<version>.json: stratum sizes, sample sizes, policy hashes

The page shows only the post text: no model output, label, platform or community, so
the labels are blind. It stores progress in the browser and exports a CSV with ids and
labels only.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from hate_detection.config import PROJECT_ROOT, load_config
from hate_detection.golden import stratified_sample

TEMPLATE = PROJECT_ROOT / "scripts" / "templates" / "annotate_golden.html"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/golden.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    st = cfg["stratify"]

    items = pd.read_csv(
        PROJECT_ROOT / data_cfg["paths"]["processed"] / "tides.csv", dtype={"id": str}
    )
    items["text"] = items["text"].fillna("")
    strat = pd.read_csv(PROJECT_ROOT / st["file"], dtype={"id": str})[["id", st["column"]]]
    df = items.merge(
        strat.rename(columns={st["column"]: "category"}), on="id", validate="one_to_one"
    )
    df["category"] = df["category"].fillna(0).astype(int)
    targets = {int(k): int(v) for k, v in cfg["targets"].items()}

    sample = stratified_sample(df, "category", st["cell"], targets, cfg["seed"])
    order = np.random.default_rng(cfg["seed"] + 1).permutation(len(sample))
    sample["order"] = order + 1
    sample = sample.sort_values("order").reset_index(drop=True)
    splits = pd.read_csv(
        PROJECT_ROOT / data_cfg["paths"]["splits"] / "random.csv", dtype={"id": str}
    )
    sample = sample.merge(splits[["id", "split"]], on="id", how="left")

    version = cfg["version"]
    out = PROJECT_ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out / f"sample_{version}.csv", index=False)

    policies = {k: (PROJECT_ROOT / p).read_text() for k, p in cfg["policies"].items()}
    payload = {
        "version": version,
        "items": [{"id": i, "text": t} for i, t in zip(sample["id"], sample["text"], strict=True)],
        "policies": policies,
    }
    data_json = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")
    page = TEMPLATE.read_text().replace("__DATA__", data_json).replace("__VERSION__", version)
    (out / f"annotate_golden_{version}.html").write_text(page)

    rep = PROJECT_ROOT / cfg["reports_dir"]
    rep.mkdir(parents=True, exist_ok=True)
    sample[["order", "id", "stratum", "weight", "split"]].to_csv(
        rep / f"sample_{version}.csv", index=False
    )
    design = {
        "version": version,
        "seed": cfg["seed"],
        "n_sampled": int(len(sample)),
        "targets": targets,
        "stratified_by": f"{st['file']} ({st['column']}) x {st['cell']}",
        "strata": {
            s: {"population": int(round(g["weight"].iloc[0] * len(g))), "sampled": int(len(g))}
            for s, g in sample.groupby("stratum")
        },
        "random_split_membership": sample["split"].value_counts().to_dict(),
        "policy_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in policies.items()},
        "note": "ids, strata and weights only; the post text stays in data/golden (git-ignored).",
    }
    (rep / f"design_{version}.json").write_text(json.dumps(design, indent=2) + "\n")
    print(
        json.dumps(
            {k: design[k] for k in ("n_sampled", "targets", "random_split_membership")}, indent=2
        )
    )
    print(f"wrote {cfg['out_dir']}/annotate_golden_{version}.html")


if __name__ == "__main__":
    main()
