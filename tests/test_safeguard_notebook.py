import ast
import json

import pytest

from hate_detection.config import PROJECT_ROOT

NOTEBOOKS = [
    PROJECT_ROOT / "notebooks" / "m4_gpt_oss_safeguard_kaggle.ipynb",
    PROJECT_ROOT / "notebooks" / "m4b_gpt_oss_safeguard_effort_pilot_kaggle.ipynb",
]
POLICY = PROJECT_ROOT / "configs" / "policies" / "anti_trans_hate_v1.md"


def code_cells(notebook) -> list[str]:
    nb = json.loads(notebook.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_embeds_the_current_policy(notebook):
    """Rebuild the notebooks (scripts/build_safeguard_notebook.py) after editing the policy."""
    embedded = [c for c in code_cells(notebook) if c.startswith("POLICY = ")]
    assert len(embedded) == 1
    value = ast.literal_eval(embedded[0].split("\n", 1)[0][len("POLICY = ") :])
    assert value == POLICY.read_text()


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_code_is_valid_python_and_stores_no_text(notebook):
    for cell in code_cells(notebook):
        ast.parse(
            "\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("!"))
        )
    scoring = next(c for c in code_cells(notebook) if "def classify" in c)
    # Only ids, levels, timings and reasoning length are stored.
    assert '"reasoning_chars": len(' in scoring
    assert '"text"' not in scoring and '"thinking":' not in scoring
