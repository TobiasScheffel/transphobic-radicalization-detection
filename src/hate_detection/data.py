"""Load datasets into a common schema.

Common schema (one row per item):

- ``id``: dataset item id (string)
- ``text``: post or comment text
- ``label``: 1 = transphobic, 0 = not transphobic
- ``platform``: source platform
- ``post_type``: post, comment or video comment
- ``community``: community or channel the item came from (audit only, never a feature)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TIDES_LABELS = {"Transphobic": 1, "Not Transphobic": 0}
TIDES_COLUMNS = {"id", "body", "label", "from", "type", "source"}
SCHEMA = ["id", "text", "label", "platform", "post_type", "community"]


def load_tides(path: str | Path) -> pd.DataFrame:
    """Load the TIDEs CSV and map it to the common schema."""
    raw = pd.read_csv(path, dtype={"id": "string"}, keep_default_na=True)
    missing = TIDES_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"TIDEs file is missing columns: {sorted(missing)}")

    unknown = set(raw["label"].dropna().unique()) - set(TIDES_LABELS)
    if unknown or raw["label"].isna().any():
        raise ValueError(
            f"Unexpected TIDEs labels: {sorted(map(str, unknown)) or 'missing values'}"
        )
    if raw["id"].duplicated().any():
        raise ValueError("TIDEs ids are not unique.")

    df = pd.DataFrame(
        {
            "id": raw["id"].astype(str),
            "text": raw["body"].fillna("").astype(str),
            "label": raw["label"].map(TIDES_LABELS).astype(int),
            "platform": raw["source"].astype(str),
            "post_type": raw["type"].astype(str),
            "community": raw["from"].astype("string").fillna("<missing>").astype(str),
        }
    )
    return df[SCHEMA]
