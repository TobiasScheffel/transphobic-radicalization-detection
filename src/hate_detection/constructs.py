"""Compare two graded policy constructs applied to the same items (D-022).

The AT policy grades the severity of content (levels 0-3); the VEEM policy grades the
state of radicalization it expresses (stages 0-3, plus 4 = interventions). These
helpers describe how the two gradings of the same items relate: a cross-tabulation,
association measures, and agreement of the binary decisions derived from each.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import cohen_kappa_score

from hate_detection.leakage import cramers_v


def crosstab(a: Sequence[int], b: Sequence[int], a_levels: int, b_levels: int) -> pd.DataFrame:
    """Counts with every level present as a row (a) or column (b), including empty ones."""
    table = pd.crosstab(pd.Series(a, name="a"), pd.Series(b, name="b"))
    return table.reindex(index=range(a_levels), columns=range(b_levels), fill_value=0)


def association(a: Sequence[int], b: Sequence[int], ordinal_b: Sequence[int] | None = None) -> dict:
    """Association between two gradings of the same items.

    Cramér's V uses all categories (nominal). Kendall's tau-b and Spearman's rho treat
    both as ordinal and use only items whose b-category is in ``ordinal_b`` (for VEEM:
    stages 0-3, leaving out interventions, which are not on the radicalization scale).
    """
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    keep = np.ones(len(a), dtype=bool) if ordinal_b is None else np.isin(b, list(ordinal_b))
    tau = kendalltau(a[keep], b[keep])  # tau-b, handles ties
    rho = spearmanr(a[keep], b[keep])
    return {
        "cramers_v": float(cramers_v(a, b)),
        "kendall_tau_b": float(tau.statistic),
        "kendall_p_value": float(tau.pvalue),
        "spearman_rho": float(rho.statistic),
        "n_ordinal": int(keep.sum()),
        "n": int(len(a)),
    }


def decision_agreement(flag_a: Sequence[bool], flag_b: Sequence[bool]) -> dict:
    """Agreement of two binary decisions on the same items, with Cohen's kappa."""
    fa, fb = np.asarray(flag_a, dtype=bool), np.asarray(flag_b, dtype=bool)
    if fa.shape != fb.shape:
        raise ValueError("flag_a and flag_b must have the same shape")
    return {
        "agreement": float((fa == fb).mean()),
        "cohen_kappa": float(cohen_kappa_score(fa, fb)),
        "both_flag": int((fa & fb).sum()),
        "only_a_flags": int((fa & ~fb).sum()),
        "only_b_flags": int((~fa & fb).sum()),
        "neither": int((~fa & ~fb).sum()),
    }
