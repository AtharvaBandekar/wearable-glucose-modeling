"""Download the public CGMacros archive without checking raw data into git."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import urllib.request
import zipfile


URL = "https://physionet.org/files/cgmacros/1.0.0/CGMacros_dateshifted365.zip"


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if root not in target.parents and target != root:
            raise RuntimeError(f"Unsafe archive path: {member.filename}")
    archive.extractall(destination)


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=Path("data/raw/cgmacros"))
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    args.target.mkdir(parents=True, exist_ok=True)
    archive_path = args.target / "CGMacros_dateshifted365.zip"
    marker = args.target / ".extracted"
    if not marker.exists():
        if not archive_path.exists():
            print("Downloading CGMacros v1.0.0 (about 627 MB)...")
            download(URL, archive_path)
        print("Extracting archive...")
        with zipfile.ZipFile(archive_path) as archive:
            safe_extract(archive, args.target)
        marker.write_text("CGMacros v1.0.0 extracted from PhysioNet\n", encoding="utf-8")
    if archive_path.exists() and not args.keep_archive:
        archive_path.unlink()
    print(f"CGMacros is ready under {args.target}")


if __name__ == "__main__":
    main()

