#!/usr/bin/env python3
"""Verify IDs, original labels, compound-disjoint splits, and masks."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrieval.dataset import (
    ID_COLUMNS,
    PAIR_COLUMNS,
    InteractionIndex,
    assert_compound_disjoint,
    compound_disjoint_split,
    prepare_interaction_dataset,
    read_interactions,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Smoke-test the retrieval dataset without using a GPU."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "SMRTnet_data.txt",
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def pair_label_set(frame):
    columns = list(PAIR_COLUMNS) + ["Label"]
    return set(frame.loc[:, columns].itertuples(index=False, name=None))


def split_compound_sets(splits):
    return {
        name: set(frame["CompoundID"])
        for name, frame in splits.as_dict().items()
    }


def main():
    args = parse_args()
    source = read_interactions(args.data)
    prepared = prepare_interaction_dataset(source)
    splits = compound_disjoint_split(
        source,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    repeated = compound_disjoint_split(
        source,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    assert_compound_disjoint(splits)

    reconstructed = pd.concat(splits.as_dict().values(), ignore_index=True)
    compounds = split_compound_sets(splits)
    no_overlap = (
        not compounds["train"] & compounds["validation"]
        and not compounds["train"] & compounds["test"]
        and not compounds["validation"] & compounds["test"]
    )
    same_seed_reproducible = all(
        set(splits.as_dict()[name]["CompoundID"])
        == set(repeated.as_dict()[name]["CompoundID"])
        for name in splits.as_dict()
    )

    # Select one training compound with at least two positives and one negative.
    train = splits.train
    positive_counts = train[train["Label"] == "1"].groupby("CompoundID").size()
    negative_counts = train[train["Label"] == "0"].groupby("CompoundID").size()
    eligible = positive_counts[(positive_counts >= 2)].index.intersection(
        negative_counts[negative_counts >= 1].index
    )
    if eligible.empty:
        raise RuntimeError(
            "No training compound has two positives and one negative for the "
            "mask test"
        )

    compound_id = int(eligible[0])
    positives = train[
        (train["CompoundID"] == compound_id) & (train["Label"] == "1")
    ].head(2)
    negative = train[
        (train["CompoundID"] == compound_id) & (train["Label"] == "0")
    ].head(1)
    mask_rows = pd.concat((positives, negative), ignore_index=True)
    compound_ids = torch.tensor(mask_rows["CompoundID"].tolist())
    rna_ids = torch.tensor(mask_rows["RNAID"].tolist())

    index = InteractionIndex(train)
    positive_mask = index.positive_mask(compound_ids, rna_ids)
    negative_mask = index.negative_mask(compound_ids, rna_ids)
    known_mask = index.known_mask(compound_ids, rna_ids)
    expected_positive_row = torch.tensor([True, True, False])
    expected_negative_row = torch.tensor([False, False, True])
    positive_mask_ok = bool(
        (positive_mask == expected_positive_row.expand_as(positive_mask))
        .all()
        .item()
    )
    negative_mask_ok = bool(
        (negative_mask == expected_negative_row.expand_as(negative_mask))
        .all()
        .item()
    )

    original_labels_retained = pair_label_set(source) == pair_label_set(prepared)
    checks = {
        "original row count retained": len(prepared) == len(source),
        "original pair labels retained": original_labels_retained,
        "no pair duplicates": not prepared.duplicated(list(PAIR_COLUMNS)).any(),
        "compound IDs added": prepared["CompoundID"].nunique() == 341,
        "RNA IDs added": prepared["RNAID"].nunique() == 6129,
        "ID columns are integral": all(
            pd.api.types.is_integer_dtype(prepared[column])
            for column in ID_COLUMNS
        ),
        "all rows assigned once": len(reconstructed) == len(prepared),
        "split pair labels reconstruct source": pair_label_set(reconstructed)
        == pair_label_set(prepared),
        "compound overlap is zero": bool(no_overlap),
        "same seed is reproducible": same_seed_reproducible,
        "multi-positive mask is correct": positive_mask_ok,
        "original-negative mask is correct": negative_mask_ok,
        "positive/negative masks do not overlap": not bool(
            (positive_mask & negative_mask).any().item()
        ),
        "known mask is their union": bool(
            (known_mask == (positive_mask | negative_mask)).all().item()
        ),
    }

    print("=" * 72)
    print("SMRTnet retrieval-dataset smoke test")
    print("=" * 72)
    print(f"source rows      : {len(source)}")
    print(f"positive rows    : {(source['Label'] == '1').sum()}")
    print(f"negative rows    : {(source['Label'] == '0').sum()}")
    print(f"unique compounds : {prepared['CompoundID'].nunique()}")
    print(f"unique RNA inputs: {prepared['RNAID'].nunique()}")

    print("\nCompound-disjoint splits")
    for name, frame in splits.as_dict().items():
        counts = frame["Label"].value_counts()
        print(
            f"  {name:10s}: compounds={frame['CompoundID'].nunique():3d}, "
            f"rows={len(frame):5d}, positive={int(counts.get('1', 0)):4d}, "
            f"negative={int(counts.get('0', 0)):5d}"
        )

    print("\nExample positive mask")
    print(positive_mask.int())
    print("Example original-negative mask")
    print(negative_mask.int())

    print("\nChecks")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL':4s}  {name}")

    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("Dataset smoke test failed: " + ", ".join(failed))

    print("\nDATASET SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
