"""Rank the opposite catalogue by ID or by a new RiboAnchor input."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from retrieval.dual_index import IPIndex
from retrieval.retrieval_validation_audit import ROOT, read_json, sha

DEFAULT_ASSETS = ROOT / "data/embeddings/search"
MODELS = ("riboprint", "ribograph", "riboanchor", "smrtnet")


def checked_file(assets, fold, name):
    assets = Path(assets)
    manifest = assets / "manifest.json"
    if not manifest.is_file():
        raise ValueError(f"Missing {manifest}. Extract the Box ZIP or specify --assets (docs/search.md).")
    key = f"fold{fold}/{name}"
    path = assets / key
    if read_json(manifest).get(key) != sha(path):
        raise ValueError(f"Checksum mismatch for {key}")
    return path


def encode(assets, fold, side, records):
    try:
        import torch
        from retrieval.dual_portable import Encoder
    except ImportError as exc:
        raise ValueError("New inputs require environments/search-encoder.txt") from exc
    torch.set_num_threads(1)
    name = "chem.pt" if side == "compound" else "rna.pt"
    return Encoder(checked_file(assets, fold, name))(records)


def rank(assets, model, fold, side, query_ids, k, *, all_compounds=False, records=None):
    """Return [queries, k] scores and zero-based candidate IDs, in rank order.

    Pass either integer query_ids or, for RiboAnchor, None and a list of raw
    records (SMILES strings or sequence/structure tuples).
    """
    if model not in MODELS or fold not in range(1, 6) or side not in ("compound", "rna"):
        raise ValueError("Invalid model, fold or query side")
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    reverse = side == "rna"
    if all_compounds and (not reverse or model == "smrtnet"):
        raise ValueError("--all-compounds requires RNA queries and a bi-encoder")
    if records is not None:
        if model != "riboanchor" or query_ids is not None:
            raise ValueError("New inputs require RiboAnchor and no query IDs")
    else:
        ids = np.asarray(query_ids)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size or ids.min() < 0:
            raise ValueError("Expected one or more non-negative integer IDs")

    path = checked_file(assets, fold, f"{model}.npz")
    with np.load(path, allow_pickle=False) as data:
        test = data["test"]
        if model == "smrtnet":
            # Only test pairs were scored by the original cross-attention model.
            matrix = data["scores"]
            if reverse:
                if ids.max() >= matrix.shape[1]:
                    raise ValueError("RNA ID outside catalogue")
                scores, candidates = matrix.T[ids], test
            else:
                if not np.isin(ids, test).all():
                    raise ValueError(f"SMRTnet requires test compound IDs for fold {fold}")
                scores, candidates = matrix[np.searchsorted(test, ids)], np.arange(matrix.shape[1])
            if not 1 <= k <= len(candidates):
                raise ValueError(f"k must be between 1 and {len(candidates)}")
            # Candidate columns are in ascending catalogue order.
            order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
            return np.take_along_axis(scores, order, axis=1), candidates[order]

        if records is None:
            vectors = data[side]
            if ids.max() >= len(vectors):
                raise ValueError(f"{side} ID outside catalogue")
            queries = vectors[ids]
        else:
            queries = encode(assets, fold, side, records)
        bank = data["compound" if reverse else "rna"]
        if reverse and not all_compounds:
            index = IPIndex(bank[test], ids=test, backend="numpy")
        else:
            index = IPIndex(bank, backend="numpy")
        return index.search(queries, k)


def catalog(side):
    path = ROOT / f"data/benchmarks/search_validation/{side}_catalog.tsv"
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--model", type=str.lower, choices=MODELS,
                        help="Default: RiboPrint for IDs, RiboAnchor for new inputs")
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("-k", type=int, default=5, help="Number of results per query (default 5)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--compound", nargs="+", metavar="ID")
    group.add_argument("--rna", nargs="+", metavar="ID")
    group.add_argument("--smiles", help="New SMILES string")
    group.add_argument("--sequence", help="31 RNA bases, paired with --structure")
    parser.add_argument("--structure", help="31 dot-bracket symbols")
    parser.add_argument("--all-compounds", action="store_true",
                        help="Search all compounds instead of the fold's test compounds")
    args = parser.parse_args(argv)
    if (args.sequence is None) != (args.structure is None):
        parser.error("Use --sequence and --structure together")

    side = "compound" if args.compound or args.smiles is not None else "rna"
    target = "rna" if side == "compound" else "compound"
    query_ids = records = None
    try:
        if args.smiles is not None:
            records = [args.smiles]
        elif args.sequence is not None:
            records = [(args.sequence.upper(), args.structure)]
        else:
            query_ids = [int(value.removeprefix(side + "_")) for value in args.compound or args.rna]
        model = args.model or ("riboanchor" if records is not None else "riboprint")
        scores, ids = rank(args.assets, model, args.fold, side, query_ids, args.k,
                           all_compounds=args.all_compounds, records=records)
        candidates = catalog(target)
    except (OSError, ValueError, KeyError, OverflowError) as exc:
        parser.error(str(exc))

    fields = ["sequence", "structure"] if target == "rna" else ["smiles"]
    pool = "test" if target == "compound" and not args.all_compounds else "all"
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "fold", "query", "pool", "rank", "candidate_id", "score", *fields])
    for i, (values, found) in enumerate(zip(scores, ids)):
        query = f"{side}_{query_ids[i]:06d}" if query_ids is not None else f"new_{side}"
        for position, (score, cid) in enumerate(zip(values, found), 1):
            row = candidates[cid]
            writer.writerow([model, args.fold, query, pool, position, row[target + "_id"],
                             float(score), *(row[field] for field in fields)])


if __name__ == "__main__":
    main()
