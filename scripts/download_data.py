#!/usr/bin/env python3
"""Download raw UCI Breast Cancer Wisconsin (Diagnostic) data and verify SHA-256 checksums."""

import csv
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
SOURCES_FILE = ROOT / "metadata" / "sources.tsv"
CHECKSUMS_FILE = ROOT / "metadata" / "checksums.sha256"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checksums() -> dict[str, str]:
    if not CHECKSUMS_FILE.exists():
        return {}
    expected = {}
    for line in CHECKSUMS_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, relpath = line.split(None, 1)
        expected[relpath.strip()] = digest.strip()
    return expected


def download_file(url: str, dest: Path, timeout: int = 30) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        out.write(resp.read())


def main() -> None:
    expected_checksums = load_checksums()

    with SOURCES_FILE.open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    for row in rows:
        relpath = row["filename"].strip()
        url = row["url"].strip()
        dest = ROOT / relpath
        dest.parent.mkdir(parents=True, exist_ok=True)

        if not dest.exists():
            print(f"Downloading {url} -> {relpath}")
            download_file(url, dest)
        else:
            print(f"Found existing {relpath}")

        actual = sha256_file(dest)
        if relpath in expected_checksums:
            if actual != expected_checksums[relpath]:
                sys.exit(
                    f"Checksum mismatch for {relpath}!\n"
                    f"  Expected: {expected_checksums[relpath]}\n"
                    f"  Actual:   {actual}"
                )
            print(f"OK (SHA-256 verified): {relpath}")
        else:
            print(f"SHA-256 ({relpath}): {actual}")


if __name__ == "__main__":
    main()
