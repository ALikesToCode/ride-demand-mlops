from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

from ride_demand.data import ChecksumMismatchError, download_dataset


def _archive(tmp_path: Path) -> tuple[str, str]:
    archive = tmp_path / "src" / "bundle.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("hour.csv", "a,b\n1,2\n")
        zf.writestr("Readme.txt", "hello\n")
    return archive.as_uri(), hashlib.sha256(archive.read_bytes()).hexdigest()


def test_download_extracts_member_when_checksum_matches(tmp_path: Path) -> None:
    url, sha = _archive(tmp_path)
    dest = tmp_path / "data" / "hour.csv"
    assert download_dataset(url, sha, "hour.csv", dest) == dest
    assert dest.read_text() == "a,b\n1,2\n"
    assert list(dest.parent.iterdir()) == [dest]  # no temporary files left behind


def test_checksum_mismatch_writes_nothing(tmp_path: Path) -> None:
    url, _ = _archive(tmp_path)
    dest = tmp_path / "data" / "hour.csv"
    with pytest.raises(ChecksumMismatchError, match="checksum mismatch"):
        download_dataset(url, "f" * 64, "hour.csv", dest)
    assert not dest.exists()


def test_missing_member_is_an_error(tmp_path: Path) -> None:
    url, sha = _archive(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"day\.csv"):
        download_dataset(url, sha, "day.csv", tmp_path / "out.csv")


def test_plain_http_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-https"):
        download_dataset("http://example.invalid/x.zip", "0" * 64, "x", tmp_path / "x")
