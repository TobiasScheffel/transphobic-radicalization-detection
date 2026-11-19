"""Download files and verify their SHA-256 checksums."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path


class ChecksumError(RuntimeError):
    """Raised when a file does not match its expected SHA-256 checksum."""


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: str | Path, expected_sha256: str) -> None:
    """Raise :class:`ChecksumError` if ``path`` does not hash to ``expected_sha256``."""
    actual = sha256_file(path)
    if actual != expected_sha256.lower():
        raise ChecksumError(f"{path}: expected sha256 {expected_sha256}, got {actual}.")


def download(url: str, dest: str | Path, expected_sha256: str, timeout: int = 120) -> bool:
    """Download ``url`` to ``dest`` and verify its checksum.

    The file is written to a temporary location first and only moved into place
    after the checksum matches, so a failed or tampered download never leaves a
    file at ``dest``.

    Returns ``True`` if a download happened, ``False`` if a verified copy already existed.
    """
    dest = Path(dest)
    if dest.exists():
        try:
            verify_checksum(dest, expected_sha256)
            return False
        except ChecksumError:
            dest.unlink()

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        verify_checksum(tmp_path, expected_sha256)
        tmp_path.replace(dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    return True
