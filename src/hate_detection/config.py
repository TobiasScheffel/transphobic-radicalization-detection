"""Load YAML configs and seed random number generators.

Every entry point reads a config from ``configs/`` and calls :func:`set_seed`
so that runs are reproducible.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a dict.

    Relative paths are resolved against the project root, so commands work the
    same from any working directory.
    """
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open(encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Config {path} must be a YAML mapping, got {type(config).__name__}.")
    return config


def set_seed(seed: int) -> None:
    """Seed Python's RNG, and NumPy / PyTorch when they are installed."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"Seed must be an int, got {type(seed).__name__}.")
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)  # noqa: NPY002 - legacy global seed for third-party code
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
