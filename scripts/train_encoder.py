"""Fine-tune mmBERT-small (plain or LP-FT, several seeds) on every split scheme and save scores.

Usage: python scripts/train_encoder.py [--config configs/m3.yaml] [--schemes random ...]

One model per split scheme (random and the four leave-one-platform-out splits), each
trained from the same pretrained weights with early stopping on validation PR-AUC.
Scores go to data/predictions/m3/<scheme>/mmbert_ft.csv (git-ignored); training
histories and timings go to reports/m3/training_encoder.json. Takes roughly 10-20
minutes per scheme on 4 CPU cores; run it in the background (see Makefile).
"""

from __future__ import annotations

import argparse
import json
import time

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

from hate_detection.config import PROJECT_ROOT, load_config, set_seed
from hate_detection.encoder import (
    ProbeConfig,
    TrainConfig,
    linear_probe,
    predict_logit_margin,
    train_classifier,
)


def load_scheme(data_cfg: dict, scheme: str) -> pd.DataFrame:
    df = pd.read_csv(PROJECT_ROOT / data_cfg["paths"]["processed"] / "tides.csv", dtype={"id": str})
    df["text"] = df["text"].fillna("")
    split = pd.read_csv(
        PROJECT_ROOT / data_cfg["paths"]["splits"] / f"{scheme}.csv", dtype={"id": str}
    )
    return df.merge(split, on="id", validate="one_to_one")


def run_name(variant: str, seed: int, base_seed: int) -> str:
    """Predictions for the base seed keep the plain variant name; other seeds get a suffix."""
    return variant if seed == base_seed else f"{variant}_s{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/m3.yaml")
    parser.add_argument("--schemes", nargs="*", help="subset of split schemes (default: all)")
    parser.add_argument("--variants", nargs="*", help="subset of variants (default: all)")
    parser.add_argument("--seeds", nargs="*", type=int, help="subset of seeds (default: all)")
    parser.add_argument(
        "--skip-existing", action="store_true", help="skip runs whose predictions already exist"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    enc = cfg["encoder"]
    base_seed = cfg["seed"]
    torch.set_num_threads(cfg["torch_threads"])
    hf_logging.set_verbosity_error()
    out_dir = PROJECT_ROOT / cfg["predictions_dir"]
    report_path = PROJECT_ROOT / cfg["reports_dir"] / "training_encoder.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(report_path.read_text()) if report_path.exists() else {}
    if "schemes" in log:  # first M3 format: single run of mmbert_ft with the base seed
        log = {"runs": {"mmbert_ft": log.pop("schemes")}, **log}
    log.setdefault("runs", {})
    log.update(
        {
            "model": enc["model"],
            "revision": enc["revision"],
            "train": enc["train"],
            "probe": enc["probe"],
            "base_seed": base_seed,
        }
    )

    tokenizer = AutoTokenizer.from_pretrained(enc["model"], revision=enc["revision"])
    for variant, vspec in enc["variants"].items():
        if args.variants and variant not in args.variants:
            continue
        for seed in args.seeds or enc["seeds"]:
            name = run_name(variant, seed, base_seed)
            for scheme in args.schemes or cfg["split_schemes"]:
                target = out_dir / scheme / f"{name}.csv"
                if args.skip_existing and target.exists():
                    print(f"=== {name} {scheme}: predictions exist, skipped", flush=True)
                    continue
                set_seed(seed)
                df = load_scheme(data_cfg, scheme)
                ids = tokenizer(df["text"].tolist(), truncation=True, max_length=enc["max_length"])[
                    "input_ids"
                ]
                df["input_ids"] = ids
                train, val = df[df["split"] == "train"], df[df["split"] == "val"]
                scored = df[df["split"].isin(["val", "test"])]
                args_train = (
                    train["input_ids"].tolist(),
                    train["label"].to_numpy(),
                    val["input_ids"].tolist(),
                    val["label"].to_numpy(),
                    tokenizer.pad_token_id,
                )
                torch.manual_seed(seed)  # also fixes the random initialization of the head
                model = AutoModelForSequenceClassification.from_pretrained(
                    enc["model"], revision=enc["revision"], num_labels=2
                )
                print(f"=== {name} {scheme}: train {len(train)}, val {len(val)}", flush=True)
                start = time.perf_counter()
                entry: dict = {}
                if vspec.get("linear_probe_first", False):
                    entry["probe"] = linear_probe(
                        model, *args_train, ProbeConfig(**enc["probe"]), seed=seed
                    )
                    print(
                        f"probe: best step {entry['probe']['best_step']}, "
                        f"val PR-AUC {entry['probe']['best_val_pr_auc']}",
                        flush=True,
                    )
                result = train_classifier(
                    model,
                    *args_train,
                    TrainConfig(**enc["train"], seed=seed),
                    log=lambda msg: print(msg, flush=True),
                )
                scores = predict_logit_margin(
                    model, scored["input_ids"].tolist(), tokenizer.pad_token_id
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    {"id": scored["id"], "split": scored["split"], "score": scores.round(6)}
                ).to_csv(target, index=False)
                entry.update(
                    {
                        "seed": seed,
                        "best_epoch": result.best_epoch,
                        "history": result.history,
                        "train_seconds": result.seconds,
                        "total_seconds": round(time.perf_counter() - start, 1),
                        "truncated_share": round(
                            sum(len(x) >= enc["max_length"] for x in ids) / len(ids), 4
                        ),
                    }
                )
                log["runs"].setdefault(name, {})[scheme] = entry
                report_path.write_text(json.dumps(log, indent=2) + "\n")
                print(
                    f"=== {name} {scheme} done: best epoch {result.best_epoch}, {result.seconds}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
