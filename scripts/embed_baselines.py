"""Frozen-encoder baselines: sentence embeddings + logistic regression.

Usage: python scripts/embed_baselines.py [--config configs/m3.yaml]

Each encoder embeds all TIDEs texts once (cached in data/embeddings/, git-ignored).
For every split scheme, a logistic regression is trained on the train embeddings with
C chosen by validation PR-AUC, and validation/test scores are written to
data/predictions/m3/<scheme>/<name>.csv. Hyperparameters and timings go to
reports/m3/training_embeddings.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

from hate_detection.config import PROJECT_ROOT, load_config, set_seed
from hate_detection.encoder import embed
from hate_detection.metrics import pr_auc


def compute_embeddings(spec: dict, texts: list[str], cache) -> tuple[np.ndarray, float]:
    """Embed all texts, or load them from the cache; returns vectors and embedding time."""
    timing = cache.with_suffix(".json")
    if cache.exists() and timing.exists():
        return np.load(cache), json.loads(timing.read_text())["embedding_seconds"]
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    model = AutoModel.from_pretrained(spec["model"], revision=spec["revision"])
    if "instruction" in spec:
        texts = [f"Instruct: {spec['instruction']}\nQuery:{t}" for t in texts]
    ids = tokenizer(texts, truncation=True, max_length=spec["max_length"])["input_ids"]
    vectors = embed(model, ids, tokenizer.pad_token_id, pooling=spec["pooling"])
    seconds = round(time.perf_counter() - start, 1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, vectors)
    timing.write_text(json.dumps({"embedding_seconds": seconds}) + "\n")
    return vectors, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/m3.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    seed = cfg["seed"]
    set_seed(seed)
    torch.set_num_threads(cfg["torch_threads"])
    hf_logging.set_verbosity_error()

    df = pd.read_csv(PROJECT_ROOT / data_cfg["paths"]["processed"] / "tides.csv", dtype={"id": str})
    df["text"] = df["text"].fillna("")
    log: dict = {"seed": seed, "encoders": {}}
    for name, spec in cfg["embeddings"]["encoders"].items():
        cache = PROJECT_ROOT / cfg["embeddings_dir"] / f"{name}_{spec['revision'][:8]}.npy"
        vectors, seconds = compute_embeddings(spec, df["text"].tolist(), cache)
        row_of = {i: k for k, i in enumerate(df["id"])}
        entry = {
            "model": spec["model"],
            "revision": spec["revision"],
            "dim": int(vectors.shape[1]),
            "embedding_seconds": seconds,
            "schemes": {},
        }
        print(f"{name}: embeddings {vectors.shape}, {seconds}s", flush=True)

        for scheme in cfg["split_schemes"]:
            split = pd.read_csv(
                PROJECT_ROOT / data_cfg["paths"]["splits"] / f"{scheme}.csv", dtype={"id": str}
            )
            split = split.merge(df[["id", "label"]], on="id")
            rows = {s: split[split["split"] == s] for s in ("train", "val", "test")}
            X = {s: vectors[[row_of[i] for i in r["id"]]] for s, r in rows.items()}
            y = {s: r["label"].to_numpy() for s, r in rows.items()}
            val_scores = {}
            for C in cfg["embeddings"]["C_grid"]:
                clf = LogisticRegression(
                    C=C, class_weight="balanced", max_iter=5000, random_state=seed
                )
                clf.fit(X["train"], y["train"])
                val_scores[C] = pr_auc(y["val"], clf.decision_function(X["val"]))
            best_C = max(val_scores, key=lambda c: (val_scores[c], -c))
            clf = LogisticRegression(
                C=best_C, class_weight="balanced", max_iter=5000, random_state=seed
            )
            clf.fit(X["train"], y["train"])
            out = PROJECT_ROOT / cfg["predictions_dir"] / scheme
            out.mkdir(parents=True, exist_ok=True)
            scored = pd.concat([rows["val"], rows["test"]])
            scores = clf.decision_function(np.vstack([X["val"], X["test"]]))
            pd.DataFrame(
                {"id": scored["id"], "split": scored["split"], "score": np.round(scores, 6)}
            ).to_csv(out / f"{name}.csv", index=False)
            entry["schemes"][scheme] = {
                "val_pr_auc_by_C": {str(c): round(v, 4) for c, v in val_scores.items()},
                "chosen_C": best_C,
            }
            print(f"  {scheme}: C={best_C}, val PR-AUC {val_scores[best_C]:.4f}", flush=True)
        log["encoders"][name] = entry

    reports = PROJECT_ROOT / cfg["reports_dir"]
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "training_embeddings.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
