"""Download the raw dataset from a pinned URL and verify its checksum."""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

_CHUNK = 1 << 16


class ChecksumMismatchError(RuntimeError):
    """The downloaded archive does not match the pinned SHA-256."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, dest: Path, timeout: float) -> None:
    if not url.startswith(("https://", "file://")):
        raise ValueError(f"refusing to download from a non-https URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "ride-demand-mlops/0.1"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=timeout) as response, dest.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out, _CHUNK)


def download_dataset(
    url: str,
    sha256: str,
    member: str,
    dest: Path,
    *,
    timeout: float = 60.0,
) -> Path:
    """Download the zip at ``url``, check it against ``sha256`` and extract ``member`` to ``dest``.

    Nothing is written to ``dest`` unless the checksum matches, so a partial or tampered
    download can never reach the pipeline.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / "archive.zip"
        logger.info("downloading dataset", extra={"url": url})
        _fetch(url, archive, timeout)
        actual = sha256_file(archive)
        if actual != sha256:
            raise ChecksumMismatchError(
                f"checksum mismatch for {url}: expected {sha256}, got {actual}"
            )
        with zipfile.ZipFile(archive) as zf:
            if member not in zf.namelist():
                raise FileNotFoundError(f"{member} not found in archive {url}")
            extracted = Path(tmp) / "member"
            with zf.open(member) as src, extracted.open("wb") as out:
                shutil.copyfileobj(src, out, _CHUNK)
        extracted.replace(dest)
    logger.info("dataset ready", extra={"path": str(dest), "sha256": sha256})
    return dest
