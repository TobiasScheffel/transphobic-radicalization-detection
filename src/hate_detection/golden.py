"""Stratified sampling for the owner-labelled golden set (step A, D-024).

Items are stratified by a model's predicted category (here: gpt-oss-safeguard's VEEM
stage) and platform, with a fixed target per category so that rare categories are
over-represented. Each sampled item carries an inverse-probability weight
(stratum size / stratum sample size), so that estimates over the golden set can be
weighted back to the full dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def allocate(available: dict[str, int], target: int) -> dict[str, int]:
    """Split ``target`` as evenly as possible over cells, capped by what each cell holds.

    Capacity a small cell cannot use is redistributed to the others. Deterministic:
    ties go to cells in sorted order.
    """
    if target < 0:
        raise ValueError("target must be non-negative")
    alloc = {k: 0 for k in available}
    remaining = min(target, sum(available.values()))
    while remaining > 0:
        open_cells = sorted(k for k in available if alloc[k] < available[k])
        share, extra = divmod(remaining, len(open_cells))
        for i, k in enumerate(open_cells):
            give = min(share + (1 if i < extra else 0), available[k] - alloc[k])
            alloc[k] += give
            remaining -= give
    return alloc


def stratified_sample(
    df: pd.DataFrame, category: str, cell: str, targets: dict[int, int], seed: int
) -> pd.DataFrame:
    """Sample ``targets[c]`` items per category ``c``, spread evenly over ``cell`` values.

    Returns the sampled rows with the columns ``stratum`` ("category|cell") and
    ``weight`` (number of items in the stratum / number sampled from it).
    """
    rng = np.random.default_rng(seed)
    parts = []
    for c, n in sorted(targets.items()):
        sub = df[df[category] == c]
        counts = sub[cell].value_counts().to_dict()
        for value, k in allocate(counts, n).items():
            if k == 0:
                continue
            pool = sub[sub[cell] == value].sort_values("id")
            picked = pool.iloc[rng.choice(len(pool), size=k, replace=False)].copy()
            picked["stratum"] = f"{c}|{value}"
            picked["weight"] = len(pool) / k
            parts.append(picked)
    return pd.concat(parts, ignore_index=True)
