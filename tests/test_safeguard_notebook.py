import ast
import json

from hate_detection.config import PROJECT_ROOT

NOTEBOOK = PROJECT_ROOT / "notebooks" / "m4_gpt_oss_safeguard_kaggle.ipynb"
POLICY = PROJECT_ROOT / "configs" / "policies" / "anti_trans_hate_v1.md"


def code_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_embeds_the_current_policy():
    """Rebuild the notebook (scripts/build_safeguard_notebook.py) after editing the policy."""
    embedded = [c for c in code_cells() if c.startswith("POLICY = ")]
    assert len(embedded) == 1
    value = ast.literal_eval(embedded[0].split("\n", 1)[0][len("POLICY = ") :])
    assert value == POLICY.read_text()


def test_notebook_code_is_valid_python_and_stores_no_text():
    for cell in code_cells():
        ast.parse(
            "\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("!"))
        )
    scoring = next(c for c in code_cells() if "def classify" in c)
    # Only ids, levels, timings and reasoning length are stored.
    assert '"reasoning_chars": len(' in scoring
    assert '"text"' not in scoring and '"thinking":' not in scoring
