"""Train the M2 baselines on every split scheme and save their scores.

Usage: python scripts/train_baselines.py [--config configs/m2.yaml]

For each split scheme (random and the four leave-one-platform-out splits) and each
model, the model is trained on the train rows; for TF-IDF models the regularization
strength C is chosen by validation PR-AUC. Validation and test scores are written to
data/predictions/m2/<scheme>/<model>.csv (git-ignored); chosen hyperparameters and
timings go to reports/m2/training.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from hate_detection.config import PROJECT_ROOT, load_config, set_seed
from hate_detection.lexicon import load_hurtlex, load_terms
from hate_detection.metrics import pr_auc
from hate_detection.models import (
    LexiconModel,
    MetadataModel,
    TfidfLogReg,
    TrivialModel,
    platform_balanced_weights,
)


def load_scheme(data_cfg: dict, scheme: str) -> pd.DataFrame:
    df = pd.read_csv(PROJECT_ROOT / data_cfg["paths"]["processed"] / "tides.csv", dtype={"id": str})
    df["text"] = df["text"].fillna("")
    split = pd.read_csv(
        PROJECT_ROOT / data_cfg["paths"]["splits"] / f"{scheme}.csv", dtype={"id": str}
    )
    return df.merge(split, on="id", validate="one_to_one")


def build(name: str, spec: dict, data_cfg: dict, seed: int, C: float | None = None):
    if name == "trivial":
        return TrivialModel()
    if name == "metadata":
        return MetadataModel(spec["columns"])
    if name == "lexicon_curated":
        return LexiconModel(load_terms(PROJECT_ROOT / spec["terms"]))
    if name == "lexicon_hurtlex":
        hl = data_cfg["datasets"]["hurtlex_en"]
        path = PROJECT_ROOT / data_cfg["paths"]["raw"] / "hurtlex_en" / hl["filename"]
        return LexiconModel(load_hurtlex(path, spec["levels"]))
    if name.startswith("tfidf_lr"):
        return TfidfLogReg(C=C, class_weight=spec["class_weight"], seed=seed)
    raise ValueError(f"Unknown model {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/m2.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    seed = cfg["seed"]
    out_dir = PROJECT_ROOT / cfg["predictions_dir"]
    log: dict = {"seed": seed, "schemes": {}}

    for scheme in cfg["split_schemes"]:
        df = load_scheme(data_cfg, scheme)
        train = df[df["split"] == "train"]
        evaluate = df[df["split"].isin(["val", "test"])]
        val = df[df["split"] == "val"]
        y_train = train["label"].to_numpy()
        log["schemes"][scheme] = {}
        (out_dir / scheme).mkdir(parents=True, exist_ok=True)

        for name, spec in cfg["models"].items():
            if (
                spec
                and spec.get("optional")
                and "terms" in spec
                and not (PROJECT_ROOT / spec["terms"]).exists()
            ):
                if scheme == cfg["split_schemes"][0]:
                    print(f"skipping {name}: {spec['terms']} not present (not published, D-025)")
                continue
            set_seed(seed)
            start = time.perf_counter()
            weights = (
                platform_balanced_weights(train["platform"], y_train)
                if name == "tfidf_lr_reweighted"
                else None
            )
            entry: dict = {}
            if "C_grid" in spec:
                val_scores = {}
                for C in spec["C_grid"]:
                    model = build(name, spec, data_cfg, seed, C).fit(train, y_train, weights)
                    val_scores[C] = pr_auc(val["label"].to_numpy(), model.score(val))
                best_C = max(val_scores, key=lambda c: (val_scores[c], -c))
                entry["val_pr_auc_by_C"] = {str(c): round(v, 4) for c, v in val_scores.items()}
                entry["chosen_C"] = best_C
                model = build(name, spec, data_cfg, seed, best_C).fit(train, y_train, weights)
            else:
                model = build(name, spec, data_cfg, seed).fit(train, y_train, weights)

            scores = model.score(evaluate)
            pd.DataFrame(
                {"id": evaluate["id"], "split": evaluate["split"], "score": np.round(scores, 8)}
            ).to_csv(out_dir / scheme / f"{name}.csv", index=False)
            entry["seconds"] = round(time.perf_counter() - start, 2)
            log["schemes"][scheme][name] = entry
            print(f"{scheme:18s} {name:20s} {entry}")

    reports = PROJECT_ROOT / cfg["reports_dir"]
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "training.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
