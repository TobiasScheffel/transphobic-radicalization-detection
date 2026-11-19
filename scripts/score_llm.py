"""Score every TIDEs item with policy-based language models (zero-shot, CPU).

Usage: python scripts/score_llm.py [--config configs/m4.yaml] [--models NAME ...] [--limit N]

No training: each model scores all items once. Results are written to
data/predictions/m4/all/<model>.csv (level probabilities, scores, seconds per item)
and split into data/predictions/m4/<scheme>/<model>.csv (val/test rows with a
``score`` column) for scripts/evaluate.py. Progress is checkpointed so an interrupted
run resumes where it stopped. Latency statistics go to reports/m4/inference.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from hate_detection.config import PROJECT_ROOT, load_config, set_seed
from hate_detection.llm import PrefixCachedScorer, level_scores


def build_messages(spec: dict) -> list[dict[str, str]]:
    policy = (PROJECT_ROOT / spec["policy"]).read_text() if "policy" in spec else None
    messages = []
    for m in spec["messages"]:
        content = m["content"].replace("{policy}", policy) if policy is not None else m["content"]
        messages.append({"role": m["role"], "content": content})
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/m4.yaml")
    parser.add_argument("--models", nargs="*", help="subset of models (default: all)")
    parser.add_argument("--limit", type=int, help="score only the first N items (smoke test)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    set_seed(cfg["seed"])
    torch.set_num_threads(cfg["torch_threads"])
    hf_logging.set_verbosity_error()
    llm = cfg["llm"]
    pred_dir = PROJECT_ROOT / cfg["predictions_dir"]
    (pred_dir / "all").mkdir(parents=True, exist_ok=True)
    report_path = PROJECT_ROOT / cfg["reports_dir"] / "inference.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(report_path.read_text()) if report_path.exists() else {}

    df = pd.read_csv(PROJECT_ROOT / data_cfg["paths"]["processed"] / "tides.csv", dtype={"id": str})
    df["text"] = df["text"].fillna("")
    if args.limit:
        df = df.head(args.limit)

    for name, spec in llm["models"].items():
        if args.models and name not in args.models:
            continue
        out_all = pred_dir / "all" / f"{name}{'_limit' if args.limit else ''}.csv"
        done = pd.read_csv(out_all, dtype={"id": str}) if out_all.exists() else None
        todo = df if done is None else df[~df["id"].isin(done["id"])]
        print(f"=== {name}: {len(todo)} of {len(df)} items to score", flush=True)
        if len(todo):
            tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
            model = AutoModelForCausalLM.from_pretrained(
                spec["model"], revision=spec["revision"], dtype=torch.float32
            )
            scorer = PrefixCachedScorer(
                model,
                tokenizer,
                build_messages(spec),
                spec["answer_prefix"],
                spec["candidates"],
                spec.get("chat_template_kwargs"),
                llm["max_content_tokens"],
            )
            report.setdefault(name, {})["prefix_tokens"] = len(scorer.prefix_ids)
            report[name]["suffix_tokens"] = len(scorer.suffix_ids)
            step = llm["checkpoint_every"]
            for start in range(0, len(todo), step):
                chunk = todo.iloc[start : start + step]
                probs, seconds = scorer.score(chunk["text"].tolist())
                rows = pd.DataFrame(
                    probs.round(6), columns=[f"p_{i}" for i in range(probs.shape[1])]
                )
                rows.insert(0, "id", chunk["id"].to_numpy())
                rows["seconds"] = seconds.round(4)
                done = rows if done is None else pd.concat([done, rows], ignore_index=True)
                done.to_csv(out_all, index=False)
                print(
                    f"  {len(done)}/{len(df)} scored, {seconds.mean():.2f}s/item in this chunk",
                    flush=True,
                )

        if args.limit:
            continue
        probs = done[[c for c in done.columns if c.startswith("p_")]].to_numpy()
        scores = level_scores(probs)
        done["score"] = scores["p_positive"].round(6)
        done["expected_level"] = scores["expected_level"].round(6)
        report[name].update(
            {
                "model": spec["model"],
                "revision": spec["revision"],
                "items": len(done),
                "seconds_per_item_mean": round(float(done["seconds"].mean()), 4),
                "seconds_per_item_p50": round(float(done["seconds"].median()), 4),
                "seconds_per_item_p95": round(float(np.percentile(done["seconds"], 95)), 4),
                "cpu_threads": cfg["torch_threads"],
            }
        )
        for scheme in cfg["split_schemes"]:
            split = pd.read_csv(
                PROJECT_ROOT / data_cfg["paths"]["splits"] / f"{scheme}.csv", dtype={"id": str}
            )
            rows = split[split["split"].isin(["val", "test"])].merge(
                done[["id", "score"]], on="id", validate="one_to_one"
            )
            (pred_dir / scheme).mkdir(parents=True, exist_ok=True)
            rows[["id", "split", "score"]].to_csv(pred_dir / scheme / f"{name}.csv", index=False)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"=== {name} done: {report[name]['seconds_per_item_mean']}s/item", flush=True)


if __name__ == "__main__":
    main()
