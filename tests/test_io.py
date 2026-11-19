import hashlib

import pytest

from hate_detection.io import ChecksumError, download, sha256_file, verify_checksum


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.csv"
    path.write_bytes(b"id,body\n1,hello\n")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_sha256_file_matches_hashlib(source):
    path, digest = source
    assert sha256_file(path) == digest


def test_verify_checksum_raises_on_mismatch(source):
    path, _ = source
    with pytest.raises(ChecksumError):
        verify_checksum(path, "0" * 64)


def test_download_verifies_and_skips_existing(source, tmp_path):
    path, digest = source
    dest = tmp_path / "out" / "data.csv"
    assert download(path.as_uri(), dest, digest) is True
    assert dest.read_bytes() == path.read_bytes()
    assert download(path.as_uri(), dest, digest) is False


def test_download_with_wrong_checksum_leaves_no_file(source, tmp_path):
    path, _ = source
    dest = tmp_path / "out" / "data.csv"
    with pytest.raises(ChecksumError):
        download(path.as_uri(), dest, "0" * 64)
    assert not dest.exists()
    assert not list(dest.parent.glob("*.part"))


def test_download_replaces_corrupted_existing_file(source, tmp_path):
    path, digest = source
    dest = tmp_path / "data.csv"
    dest.write_bytes(b"corrupted")
    assert download(path.as_uri(), dest, digest) is True
    assert sha256_file(dest) == digest
