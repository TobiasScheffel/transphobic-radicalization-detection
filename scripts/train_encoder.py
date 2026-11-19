"""Fine-tune mmBERT-small on every split scheme and save its scores.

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
from hate_detection.encoder import TrainConfig, predict_logit_margin, train_classifier


def load_scheme(data_cfg: dict, scheme: str) -> pd.DataFrame:
    df = pd.read_csv(PROJECT_ROOT / data_cfg["paths"]["processed"] / "tides.csv", dtype={"id": str})
    df["text"] = df["text"].fillna("")
    split = pd.read_csv(
        PROJECT_ROOT / data_cfg["paths"]["splits"] / f"{scheme}.csv", dtype={"id": str}
    )
    return df.merge(split, on="id", validate="one_to_one")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/m3.yaml")
    parser.add_argument("--schemes", nargs="*", help="subset of split schemes (default: all)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    enc = cfg["encoder"]
    seed = cfg["seed"]
    torch.set_num_threads(cfg["torch_threads"])
    hf_logging.set_verbosity_error()
    out_dir = PROJECT_ROOT / cfg["predictions_dir"]
    report_path = PROJECT_ROOT / cfg["reports_dir"] / "training_encoder.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(report_path.read_text()) if report_path.exists() else {"schemes": {}}
    log.update(
        {"model": enc["model"], "revision": enc["revision"], "train": enc["train"], "seed": seed}
    )

    tokenizer = AutoTokenizer.from_pretrained(enc["model"], revision=enc["revision"])
    for scheme in args.schemes or cfg["split_schemes"]:
        set_seed(seed)
        df = load_scheme(data_cfg, scheme)
        ids = tokenizer(df["text"].tolist(), truncation=True, max_length=enc["max_length"])[
            "input_ids"
        ]
        df["input_ids"] = ids
        train, val = df[df["split"] == "train"], df[df["split"] == "val"]
        scored = df[df["split"].isin(["val", "test"])]

        model = AutoModelForSequenceClassification.from_pretrained(
            enc["model"], revision=enc["revision"], num_labels=2
        )
        print(f"=== {scheme}: train {len(train)}, val {len(val)}", flush=True)
        start = time.perf_counter()
        result = train_classifier(
            model,
            train["input_ids"].tolist(),
            train["label"].to_numpy(),
            val["input_ids"].tolist(),
            val["label"].to_numpy(),
            tokenizer.pad_token_id,
            TrainConfig(**enc["train"], seed=seed),
            log=lambda msg: print(msg, flush=True),
        )
        scores = predict_logit_margin(model, scored["input_ids"].tolist(), tokenizer.pad_token_id)
        (out_dir / scheme).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"id": scored["id"], "split": scored["split"], "score": scores.round(6)}
        ).to_csv(out_dir / scheme / f"{enc['name']}.csv", index=False)
        log["schemes"][scheme] = {
            "best_epoch": result.best_epoch,
            "history": result.history,
            "train_seconds": result.seconds,
            "total_seconds": round(time.perf_counter() - start, 1),
            "truncated_share": round(sum(len(x) >= enc["max_length"] for x in ids) / len(ids), 4),
        }
        report_path.write_text(json.dumps(log, indent=2) + "\n")
        print(f"=== {scheme} done: best epoch {result.best_epoch}, {result.seconds}s", flush=True)


if __name__ == "__main__":
    main()
