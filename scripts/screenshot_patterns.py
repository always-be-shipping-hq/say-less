"""Group explicitly selected screenshots by identical bytes. No scans or moves."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".heic"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def group_selected(paths):
    """Return lists of 1-based selection numbers, not filenames or identities."""
    paths = list(paths)
    if not paths or len(paths) > 100:
        raise ValueError("Select between 1 and 100 images.")
    groups = {}
    for index, path in enumerate(paths, 1):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Selection {index} is not a regular image file.")
        groups.setdefault(sha256_file(path), []).append(index)
    return list(groups.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        for group in group_selected(args.files):
            print("Group:", *group)
    except (ValueError, OSError) as error:
        parser.exit(2, str(error) + "\n" if isinstance(error, ValueError) else "Could not read selection.\n")
