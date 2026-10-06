"""Package a validated bundle, checking bytes before and after ZIP creation.

Run rna-validate-model first; this transport check does not replace inference
validation. The ZIP is published only after every archived file is verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


def _digest(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _descriptors(value):
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            yield value
        else:
            for child in value.values():
                yield from _descriptors(child)


def package_bundle(root: Path, output: Path) -> str:
    root = root.resolve()
    output = output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Archive must be outside the model directory")
    if output.exists() or output.with_suffix(output.suffix + ".sha256").exists():
        raise FileExistsError(output)
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlinks are not distributable: {path}")
        if path.is_file():
            with path.open("rb") as handle:
                hashes[path.relative_to(root).as_posix()] = _digest(handle)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    seen = set()
    for descriptor in _descriptors(manifest):
        relative = descriptor["path"]
        path = PurePosixPath(relative)
        if (path.is_absolute() or ".." in path.parts or "\\" in relative
                or ":" in relative or str(path) != relative or relative in seen):
            raise ValueError(f"Invalid or duplicate manifest path: {relative}")
        seen.add(relative)
        if hashes.get(relative) != descriptor["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {relative}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bundle-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for relative in hashes:
                archive.write(root / relative, f"models/models_v1/{relative}")
        with zipfile.ZipFile(staged) as archive:
            for relative, expected in hashes.items():
                with archive.open(f"models/models_v1/{relative}") as handle:
                    if _digest(handle) != expected:
                        raise ValueError(f"Archived SHA-256 mismatch: {relative}")
        with staged.open("rb") as handle:
            checksum = _digest(handle)
        checksum_path = output.with_suffix(output.suffix + ".sha256")
        staged_checksum = Path(temp) / checksum_path.name
        staged_checksum.write_text(f"{checksum}  {output.name}\n", encoding="utf-8")
        os.replace(staged, output)
        os.replace(staged_checksum, checksum_path)
    return checksum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"{package_bundle(args.model, args.output)}  {args.output.name}")
