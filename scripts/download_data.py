"""Download the datasets used by the project and verify their checksums.

Usage: python scripts/download_data.py [--config configs/data.yaml]

TIDEs and the HurtLex English lexicon are downloaded automatically.
Counter (signed request form) and HateDay
(gated) are optional; see docs/DATA.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hate_detection.config import PROJECT_ROOT, load_config
from hate_detection.io import download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    config = load_config(args.config)

    for name in ("tides", "hurtlex_en"):
        spec = config["datasets"][name]
        dest = PROJECT_ROOT / config["paths"]["raw"] / name / spec["filename"]
        url = spec["url"].format(revision=spec.get("revision", ""))
        downloaded = download(url, dest, spec["sha256"])
        status = "downloaded" if downloaded else "already present"
        print(f"{name}: {status}, sha256 verified -> {Path(dest).relative_to(PROJECT_ROOT)}")
    print("counter, hateday: optional, not downloaded (see docs/DATA.md)")


if __name__ == "__main__":
    main()
