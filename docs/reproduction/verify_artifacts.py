#!/usr/bin/env python3
"""Verify files and model directories recorded in ARTIFACT_MANIFEST.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("ARTIFACT_MANIFEST.json"),
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="check paths, types, counts, and sizes without reading file contents",
    )
    return parser.parse_args()


def walk(node: Any, pointer: str = "$") -> Iterator[tuple[str, dict[str, Any]]]:
    if isinstance(node, dict):
        if isinstance(node.get("path"), str):
            yield pointer, node
        for key, value in node.items():
            yield from walk(value, f"{pointer}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from walk(value, f"{pointer}[{index}]")


def resolve(path_value: str, repository_root: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else repository_root / path


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify_file(
    pointer: str,
    item: dict[str, Any],
    repository_root: Path,
    metadata_only: bool,
) -> list[str]:
    failures: list[str] = []
    path = resolve(item["path"], repository_root)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return [f"{pointer}: missing file: {path}"]
    if not stat.S_ISREG(info.st_mode):
        return [f"{pointer}: expected regular file: {path}"]
    expected_size = item.get("size_bytes")
    if expected_size is not None and info.st_size != expected_size:
        failures.append(
            f"{pointer}: size mismatch for {path}: {info.st_size} != {expected_size}"
        )
    expected_sha = item.get("sha256")
    if expected_sha is not None and not metadata_only:
        actual_sha = digest(path)
        if actual_sha != expected_sha:
            failures.append(
                f"{pointer}: SHA256 mismatch for {path}: {actual_sha} != {expected_sha}"
            )
    return failures


def verify_directory(
    pointer: str, item: dict[str, Any], repository_root: Path
) -> list[str]:
    failures: list[str] = []
    path = resolve(item["path"], repository_root)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return [f"{pointer}: missing directory: {path}"]
    if not stat.S_ISDIR(info.st_mode):
        return [f"{pointer}: expected directory: {path}"]
    children = list(path.iterdir())
    regular = [child for child in children if child.is_file() and not child.is_symlink()]
    unexpected = [child for child in children if child not in regular]
    if unexpected:
        failures.append(
            f"{pointer}: non-regular or nested entries: "
            + ", ".join(str(child) for child in unexpected)
        )
    expected_count = item.get("file_count")
    if expected_count is not None and len(regular) != expected_count:
        failures.append(
            f"{pointer}: file count mismatch for {path}: "
            f"{len(regular)} != {expected_count}"
        )
    expected_bytes = item.get("total_file_bytes")
    actual_bytes = sum(child.stat().st_size for child in regular)
    if expected_bytes is not None and actual_bytes != expected_bytes:
        failures.append(
            f"{pointer}: file-byte mismatch for {path}: "
            f"{actual_bytes} != {expected_bytes}"
        )
    return failures


def main() -> int:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    repository_root = manifest_path.parents[2]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    checked_files = 0
    checked_directories = 0
    seen: set[tuple[str, str]] = set()

    for pointer, item in walk(manifest):
        key = (item["path"], item.get("kind", "file"))
        if key in seen:
            continue
        seen.add(key)
        if item.get("kind") == "directory":
            checked_directories += 1
            failures.extend(verify_directory(pointer, item, repository_root))
        elif "sha256" in item and "size_bytes" in item:
            checked_files += 1
            failures.extend(
                verify_file(pointer, item, repository_root, args.metadata_only)
            )

    result = {
        "manifest": str(manifest_path),
        "metadata_only": args.metadata_only,
        "checked_files": checked_files,
        "checked_directories": checked_directories,
        "failures": failures,
        "ok": not failures,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
