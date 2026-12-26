"""Package the committed source and verified five-fold search assets for Box."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import posixpath
import subprocess
import tarfile
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from retrieval.search_page import render

ROOT = Path(__file__).resolve().parents[1]
ASSETS = "data/embeddings/search"
FILES = ("riboprint.npz", "ribograph.npz", "riboanchor.npz", "smrtnet.npz", "chem.pt", "rna.pt")


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT)


def source_files(commit):
    # Resolve aliases against Git's snapshot, never against the working directory.
    snapshot = io.BytesIO(git("archive", "--format=tar", commit))
    with tarfile.open(fileobj=snapshot) as archive:
        files = {m.name: m for m in archive if not m.isdir()
                 and m.name not in {".gitignore", "scripts/hpc/run_library_expansion.sh"}
                 and not m.name.startswith("experiments/library_expansion/")}
        for name, member in files.items():
            target = name
            matches = [name]
            if member.issym():
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), member.linkname))
                matches = [p for p in files if p == target or p.startswith(target + "/")]
                if not matches:
                    raise ValueError(f"Missing tracked target for {name}")
            for path in matches:
                item = files[path]
                if not item.isfile():
                    raise ValueError(f"Expected a tracked regular file: {path}")
                yield name + path[len(target):], archive.extractfile(item).read(), item.mode


def search_files(assets):
    raw = (assets / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if set(manifest) != {f"fold{i}/{name}" for i in range(1, 6) for name in FILES}:
        raise ValueError("Expected exactly six search files per fold")
    yield f"{ASSETS}/manifest.json", raw, 0o644
    for name, digest in sorted(manifest.items()):
        data = (assets / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        yield f"{ASSETS}/{name}", data, 0o644


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ROOT / ASSETS)
    args = parser.parse_args()
    output = args.output
    checksum = output.with_name(output.name + ".sha256")
    if output.exists() or checksum.exists():
        parser.error("Choose a new archive and checksum path")
    if git("status", "--porcelain", "--untracked-files=no"):
        parser.error("Commit tracked changes before packaging")
    commit = git("rev-parse", "HEAD").decode().strip()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "release.zip"
        with ZipFile(staged, "x") as bundle:
            bundle.writestr(ZipInfo("SMRTnet/COMMIT.txt"), commit + "\n")
            bundle.writestr(ZipInfo("SMRTnet/search.html"), render(args.assets),
                            compress_type=ZIP_DEFLATED)
            for entries in (source_files(commit), search_files(args.assets)):
                for name, data, mode in entries:
                    info = ZipInfo("SMRTnet/" + name)
                    info.create_system = 3
                    info.external_attr = (0o755 if mode & 0o111 else 0o644) << 16
                    bundle.writestr(info, data, compress_type=ZIP_DEFLATED)
        digest = hashlib.sha256()
        with staged.open("rb") as src, output.open("xb") as dst:
            while chunk := src.read(1024 * 1024):
                digest.update(chunk)
                dst.write(chunk)
        with checksum.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(f"{digest.hexdigest()}  {output.name}\n")
    print(f"{output} ({commit})")


if __name__ == "__main__":
    main()
