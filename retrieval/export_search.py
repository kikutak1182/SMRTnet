"""Export verified public-fold search assets from the original experiment runs."""

import argparse
import csv
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from retrieval.retrieval_validation_audit import ROOT, catalogue, read_json, sha, write_json


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def checked_catalogue(protocol):
    for name, digest in protocol["sources"].items():
        if name.startswith(("data/", "dataset_cv_best/")):
            checked(ROOT / name, digest)
    data = catalogue()
    for side in ("compound", "rna"):
        path = ROOT / f"data/benchmarks/search_validation/{side}_catalog.tsv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream, delimiter="\t")
            next(rows)
            expected = [[f"{side}_{i:06d}", *([v] if side == "compound" else v)]
                        for i, v in enumerate(data[side + "s"])]
            if list(rows) != expected:
                raise ValueError(f"Catalogue ID or row mismatch: {path}")
    return data


def matrix(values, shape):
    if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"Expected a finite float32 matrix of shape {shape}")
    return values


def export_fold(runs, smrtnet, output, fold, data, plan, hashes):
    split = data["splits"][fold]
    test = np.asarray(split["test"], dtype=np.int64)
    nc, nr = len(data["compounds"]), len(data["rnas"])
    folder = output / f"fold{fold}"
    folder.mkdir()

    def save_vectors(name, path, width, prefix="", columns=slice(None)):
        with np.load(path, allow_pickle=False) as z:
            c = matrix(z[prefix + "compound"][:, columns], (nc, width))
            r = matrix(z[prefix + "rna"][:, columns], (nr, width))
        np.savez_compressed(folder / f"{name}.npz", test=test, compound=c, rna=r)

    for family in ("inductive", "control"):
        base = runs / f"dual_{family}_20261216/fold{fold}"
        inputs = plan["inputs"][family]
        meta = read_json(checked(base.with_suffix(".json"), inputs["meta"]))
        path = checked(base.with_suffix(".npz"), inputs["vectors"])
        if meta["fold"] != fold:
            raise ValueError(f"Fold mismatch: {base}")
        if family == "inductive":
            if meta["split"] != split:
                raise ValueError(f"Split mismatch: {base}")
            # The two selected recipes change order in fold 4. Preserve their saved scale.
            start = 256 * meta["selected"].index("masked")
            save_vectors("riboprint", path, 256, columns=slice(start, start + 256))
        else:
            if meta["order"] != "ascending global catalogue ID":
                raise ValueError(f"Catalogue order mismatch: {base}")
            save_vectors("ribograph", path, 384)

    anchor = runs / f"dual_final_20261218/fold{fold}"
    selection = read_json(checked(anchor / "selection.json", plan["sha256"]))
    if selection["fold"] != fold or selection["split"] != split:
        raise ValueError(f"Fold or split mismatch: {anchor}")
    files = selection["files"]
    vectors = checked(anchor / "vectors.npz", files["vectors.npz"])
    save_vectors("riboanchor", vectors, 320, prefix="compact320_")
    for name in ("chem.pt", "rna.pt"):
        shutil.copyfile(anchor / name, folder / name)
        checked(folder / name, files[name])

    name = f"cv{fold}/original_smrtnet/test.npz"
    with np.load(checked(smrtnet / name, hashes[name]), allow_pickle=False) as z:
        if (not np.array_equal(z["compound_ids"], test)
                or z["rna_ids"].tolist() != [f"rna_{i:06d}" for i in range(nr)]):
            raise ValueError(f"SMRTnet ID order mismatch: {name}")
        scores = matrix(z["scores"], (len(test), nr))
    np.savez_compressed(folder / "smrtnet.npz", test=test, scores=scores)


def export(source, output, smrtnet=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    source = source.resolve()
    if smrtnet is None:
        smrtnet = source.parent / "rna-retrieval/artifacts/smrtnet_cv5_200_constant_20261015"
    results = ROOT / "results/dual_encoder_20261218"
    digest = read_json(results / "verification.json")["protocol_sha256"]
    protocol = read_json(checked(results / "protocol.json", digest))["protocol"]
    hashes = read_json(ROOT / "results/riboprint/smrtnet_sha256.json")
    data = checked_catalogue(protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "search"
        stage.mkdir()
        for fold in range(1, 6):
            export_fold(source / "runs", smrtnet, stage, fold, data,
                        protocol["folds"][str(fold)], hashes)
        manifest = {p.relative_to(stage).as_posix(): sha(p) for p in sorted(stage.glob("fold*/*"))}
        write_json(stage / "manifest.json", manifest)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="SMRTnet root containing runs/")
    parser.add_argument("--smrtnet", type=Path, help="Directory containing cv*/original_smrtnet/")
    parser.add_argument("--output", type=Path, default=ROOT / "data/embeddings/search")
    args = parser.parse_args()
    try:
        export(args.source, args.output, args.smrtnet)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Exported 5 folds to {args.output}")


if __name__ == "__main__":
    main()
