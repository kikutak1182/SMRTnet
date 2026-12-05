"""Prepare the original SMRTnet interactions for bi-encoder training.

The source file is a headerless TSV with four columns::

    SMILES  Sequence  Structure  Label

Both released positive (1) and negative (0) rows are retained. This module
does not synthesize random negatives. It adds stable compound/RNA identifiers,
creates compound-disjoint train/validation/test splits, and builds masks that
describe known relationships inside a compound-by-RNA score matrix.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler


PathLike = Union[str, Path]
REPO_ROOT = Path(__file__).resolve().parents[1]

# The released package imports LM_RNA/LM_Mol as top-level modules.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SOURCE_COLUMNS = ("SMILES", "Sequence", "Structure", "Label")
PAIR_COLUMNS = ("SMILES", "Sequence", "Structure")
RNA_COLUMNS = ("Sequence", "Structure")
ID_COLUMNS = ("CompoundID", "RNAID")
PREPARED_COLUMNS = SOURCE_COLUMNS + ID_COLUMNS
POSITIVE_LABEL = "1"
NEGATIVE_LABEL = "0"
EXPECTED_RNA_LENGTH = 31


def _normalise_interactions(
    frame: pd.DataFrame,
    expected_rna_length: Optional[int] = EXPECTED_RNA_LENGTH,
) -> pd.DataFrame:
    """Return a validated copy in canonical SMRTnet column format."""
    missing = [column for column in SOURCE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            "Interaction data is missing required column(s): "
            + ", ".join(missing)
        )

    result = frame.loc[:, list(SOURCE_COLUMNS)].copy()
    for column in SOURCE_COLUMNS:
        if result[column].isna().any():
            raise ValueError(f"Interaction data contains a missing {column}")
        result[column] = result[column].astype(str).str.strip()
        if result[column].eq("").any():
            raise ValueError(f"Interaction data contains an empty {column}")

    invalid_labels = sorted(
        set(result["Label"]) - {POSITIVE_LABEL, NEGATIVE_LABEL}
    )
    if invalid_labels:
        raise ValueError(
            "Label must be 0 or 1; found: " + ", ".join(invalid_labels)
        )

    unequal_lengths = result["Sequence"].str.len() != result[
        "Structure"
    ].str.len()
    if unequal_lengths.any():
        row = result.index[unequal_lengths][0]
        raise ValueError(
            f"RNA sequence and structure lengths differ at row {row}"
        )

    if expected_rna_length is not None:
        wrong_length = result["Sequence"].str.len() != expected_rna_length
        if wrong_length.any():
            row = result.index[wrong_length][0]
            actual = len(result.loc[row, "Sequence"])
            raise ValueError(
                f"RNA at row {row} has length {actual}; released SMRTnet "
                f"expects {expected_rna_length} nt"
            )

    invalid_sequence = ~result["Sequence"].str.fullmatch(r"[AUCG]+")
    if invalid_sequence.any():
        row = result.index[invalid_sequence][0]
        raise ValueError(f"RNA sequence contains an invalid base at row {row}")

    invalid_structure = ~result["Structure"].str.fullmatch(r"[().]+")
    if invalid_structure.any():
        row = result.index[invalid_structure][0]
        raise ValueError(
            f"RNA structure contains an invalid character at row {row}"
        )

    return result.reset_index(drop=True)


def read_interactions(path: PathLike) -> pd.DataFrame:
    """Read and validate the original headerless SMRTnet interaction TSV."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Interaction data was not found: {path}")

    frame = pd.read_csv(path, sep="\t", header=None, dtype=str)
    if frame.shape[1] != len(SOURCE_COLUMNS):
        raise ValueError(
            f"Expected {len(SOURCE_COLUMNS)} tab-separated columns in {path}, "
            f"found {frame.shape[1]}"
        )
    frame.columns = SOURCE_COLUMNS
    return _normalise_interactions(frame)


def _remove_duplicate_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject contradictory labels and collapse exact duplicate pairs."""
    label_counts = frame.groupby(list(PAIR_COLUMNS), sort=False)["Label"].nunique()
    conflicts = label_counts[label_counts > 1]
    if not conflicts.empty:
        first = conflicts.index[0]
        raise ValueError(
            "The same compound-RNA pair has both labels 0 and 1: "
            f"SMILES={first[0]!r}, Sequence={first[1]!r}, "
            f"Structure={first[2]!r}"
        )
    return frame.drop_duplicates(list(PAIR_COLUMNS), keep="first").reset_index(
        drop=True
    )


def add_stable_ids(frame: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic integer IDs based on exact model inputs.

    ``CompoundID`` identifies an exact SMILES string. ``RNAID`` identifies the
    pair ``(Sequence, Structure)`` because both are consumed by the RNA encoder.
    Sorting the keys before numbering makes IDs independent of source row order.
    No chemical canonicalization or RNA similarity clustering is performed.
    """
    frame = _normalise_interactions(frame)
    frame = _remove_duplicate_pairs(frame)

    compound_keys = sorted(frame["SMILES"].unique())
    rna_keys = sorted(
        set(
            frame.loc[:, list(RNA_COLUMNS)].itertuples(index=False, name=None)
        )
    )
    compound_to_id = {smiles: index for index, smiles in enumerate(compound_keys)}
    rna_to_id = {rna: index for index, rna in enumerate(rna_keys)}

    result = frame.copy()
    result["CompoundID"] = result["SMILES"].map(compound_to_id).astype("int64")
    result["RNAID"] = [
        rna_to_id[(sequence, structure)]
        for sequence, structure in result.loc[:, list(RNA_COLUMNS)].itertuples(
            index=False, name=None
        )
    ]
    result["RNAID"] = result["RNAID"].astype("int64")
    return result.loc[:, list(PREPARED_COLUMNS)].reset_index(drop=True)


def prepare_interaction_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep original 0/1 records and add stable IDs; generate nothing."""
    return add_stable_ids(frame)


@dataclass(frozen=True)
class CompoundDisjointSplits:
    """Three dataframes whose exact SMILES/CompoundID sets do not overlap."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def as_dict(self) -> Dict[str, pd.DataFrame]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


def _validate_split_fractions(
    train_fraction: float,
    validation_fraction: float,
) -> None:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError(
            "train_fraction + validation_fraction must be less than 1"
        )


def assert_compound_disjoint(splits: CompoundDisjointSplits) -> None:
    """Raise if any exact compound occurs in more than one split."""
    compound_sets = {
        name: set(frame["CompoundID"])
        for name, frame in splits.as_dict().items()
    }
    overlaps = {
        "train/validation": compound_sets["train"]
        & compound_sets["validation"],
        "train/test": compound_sets["train"] & compound_sets["test"],
        "validation/test": compound_sets["validation"]
        & compound_sets["test"],
    }
    nonempty = {name: values for name, values in overlaps.items() if values}
    if nonempty:
        details = ", ".join(
            f"{name}={len(values)}" for name, values in nonempty.items()
        )
        raise ValueError(f"Compound leakage detected: {details}")


def compound_disjoint_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> CompoundDisjointSplits:
    """Split whole compounds, never individual interaction rows.

    Fractions are applied to the number of unique compounds. Row fractions may
    differ because compounds have different numbers of RNA pairs. The test
    fraction is ``1 - train_fraction - validation_fraction``.
    """
    _validate_split_fractions(train_fraction, validation_fraction)
    prepared = prepare_interaction_dataset(frame)
    compound_ids = sorted(prepared["CompoundID"].unique().tolist())
    if len(compound_ids) < 3:
        raise ValueError("At least three compounds are required for three splits")

    random.Random(seed).shuffle(compound_ids)
    train_count = round(len(compound_ids) * train_fraction)
    validation_count = round(len(compound_ids) * validation_fraction)
    test_count = len(compound_ids) - train_count - validation_count
    if min(train_count, validation_count, test_count) <= 0:
        raise ValueError(
            "Split fractions leave an empty split for the available compounds"
        )

    train_ids = set(compound_ids[:train_count])
    validation_end = train_count + validation_count
    validation_ids = set(compound_ids[train_count:validation_end])
    test_ids = set(compound_ids[validation_end:])

    def select(ids: set) -> pd.DataFrame:
        return prepared[prepared["CompoundID"].isin(ids)].reset_index(drop=True)

    splits = CompoundDisjointSplits(
        train=select(train_ids),
        validation=select(validation_ids),
        test=select(test_ids),
    )
    assert_compound_disjoint(splits)

    if sum(len(part) for part in splits.as_dict().values()) != len(prepared):
        raise RuntimeError("Split rows do not reconstruct the prepared dataset")
    return splits


def released_cv_split(
    frame: pd.DataFrame,
    split_dir: PathLike = REPO_ROOT / "dataset_cv_best",
    fold: int = 1,
) -> CompoundDisjointSplits:
    """Use the released backbone's exact compound lists, retaining global IDs.

    Reject overlaps and incomplete coverage rather than silently excluding rows.
    The caller must separately verify that its backbone corresponds to this fold.
    """
    if fold not in range(1, 6):
        raise ValueError("Released CV fold must be between 1 and 5")
    prepared = prepare_interaction_dataset(frame)
    split_dir = Path(split_dir).expanduser().resolve()
    compound_sets = {}
    for name, suffix in (("train", "train"), ("validation", "valid"), ("test", "test")):
        path = split_dir / f"smi_{suffix}{fold}.txt"
        values = path.read_text().splitlines()
        if not values or any(not value or value != value.strip() for value in values):
            raise ValueError(f"Empty or malformed compound list: {path}")
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate compound in {path}")
        compound_sets[name] = set(values)
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if compound_sets[left] & compound_sets[right]:
            raise ValueError(f"Compound leakage in released CV lists: {left}/{right}")
    source_compounds = set(prepared["SMILES"])
    listed_compounds = set.union(*compound_sets.values())
    if source_compounds != listed_compounds:
        raise ValueError(
            "Released CV lists do not exactly cover the source compounds: "
            f"missing={len(source_compounds - listed_compounds)}, "
            f"extra={len(listed_compounds - source_compounds)}"
        )
    splits = CompoundDisjointSplits(**{
        name: prepared[prepared["SMILES"].isin(values)].reset_index(drop=True)
        for name, values in compound_sets.items()
    })
    assert_compound_disjoint(splits)
    return splits


class InteractionIndex:
    """Index known positive and negative relationships by stable IDs.

    A mask has shape ``[number of compounds, number of RNAs]`` and aligns with
    ``SMRTnetBiEncoder.similarity(compound_embeddings, rna_embeddings)``.
    Unknown cross-combinations are False in both positive and negative masks.
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        required = set(PREPARED_COLUMNS)
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(
                "Prepared interactions are missing: " + ", ".join(missing)
            )

        labels_by_pair: Dict[Tuple[int, int], str] = {}
        for compound_id, rna_id, label in frame.loc[
            :, ["CompoundID", "RNAID", "Label"]
        ].itertuples(index=False, name=None):
            key = (int(compound_id), int(rna_id))
            label = str(label)
            previous = labels_by_pair.get(key)
            if previous is not None and previous != label:
                raise ValueError(
                    f"ID pair {key} has conflicting labels {previous} and {label}"
                )
            labels_by_pair[key] = label

        self._positive_pairs = frozenset(
            key for key, label in labels_by_pair.items() if label == POSITIVE_LABEL
        )
        self._negative_pairs = frozenset(
            key for key, label in labels_by_pair.items() if label == NEGATIVE_LABEL
        )

    @property
    def positive_pairs(self) -> frozenset:
        return self._positive_pairs

    @property
    def negative_pairs(self) -> frozenset:
        return self._negative_pairs

    @staticmethod
    def _ids_to_list(ids: Union[Tensor, Iterable[int]]) -> list:
        if isinstance(ids, Tensor):
            if ids.ndim != 1:
                raise ValueError(f"IDs must be one-dimensional, got {ids.shape}")
            return [int(value) for value in ids.detach().cpu().tolist()]
        return [int(value) for value in ids]

    def _build_mask(
        self,
        compound_ids: Union[Tensor, Iterable[int]],
        rna_ids: Union[Tensor, Iterable[int]],
        relationships: frozenset,
        device: Optional[torch.device] = None,
    ) -> Tensor:
        compound_values = self._ids_to_list(compound_ids)
        rna_values = self._ids_to_list(rna_ids)
        values = [
            [
                (compound_id, rna_id) in relationships
                for rna_id in rna_values
            ]
            for compound_id in compound_values
        ]
        return torch.tensor(values, dtype=torch.bool, device=device)

    def positive_mask(
        self,
        compound_ids: Union[Tensor, Iterable[int]],
        rna_ids: Union[Tensor, Iterable[int]],
        device: Optional[torch.device] = None,
    ) -> Tensor:
        """Return True exactly where a known label-1 pair exists."""
        return self._build_mask(
            compound_ids, rna_ids, self._positive_pairs, device=device
        )

    def negative_mask(
        self,
        compound_ids: Union[Tensor, Iterable[int]],
        rna_ids: Union[Tensor, Iterable[int]],
        device: Optional[torch.device] = None,
    ) -> Tensor:
        """Return True exactly where an original label-0 pair exists."""
        return self._build_mask(
            compound_ids, rna_ids, self._negative_pairs, device=device
        )

    def known_mask(
        self,
        compound_ids: Union[Tensor, Iterable[int]],
        rna_ids: Union[Tensor, Iterable[int]],
        device: Optional[torch.device] = None,
    ) -> Tensor:
        """Return True for either a known positive or original negative."""
        return self.positive_mask(
            compound_ids, rna_ids, device=device
        ) | self.negative_mask(compound_ids, rna_ids, device=device)


@dataclass
class RetrievalBatch:
    """One collated batch in the tensor layout expected by the bi-encoder."""

    graph: Any
    compound_input_ids: Tensor
    compound_attention_mask: Tensor
    rna_local: Tensor
    rna_input_ids: Tensor
    rna_attention_mask: Tensor
    labels: Tensor
    compound_ids: Tensor
    rna_ids: Tensor

    def to(self, device: torch.device) -> "RetrievalBatch":
        """Move model inputs to a device while keeping relationship IDs on CPU."""
        return RetrievalBatch(
            graph=self.graph.to(device),
            compound_input_ids=self.compound_input_ids.to(device),
            compound_attention_mask=self.compound_attention_mask.to(device),
            rna_local=self.rna_local.to(device),
            rna_input_ids=self.rna_input_ids.to(device),
            rna_attention_mask=self.rna_attention_mask.to(device),
            labels=self.labels.to(device),
            compound_ids=self.compound_ids,
            rna_ids=self.rna_ids,
        )


class SMRTnetPairDataset(Dataset):
    """Adapt prepared interaction rows to the original SMRTnet preprocessing."""

    def __init__(self, frame: pd.DataFrame, config: Any) -> None:
        missing = [column for column in PREPARED_COLUMNS if column not in frame]
        if missing:
            raise ValueError(
                "SMRTnetPairDataset requires prepared columns: "
                + ", ".join(missing)
            )

        from smrtnet.loader import data_process_loader

        self.frame = frame.loc[:, list(PREPARED_COLUMNS)].reset_index(drop=True)
        self._base_dataset = data_process_loader(
            self.frame.index.values,
            self.frame["Label"].values,
            self.frame,
            config,
        )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> Tuple[Any, ...]:
        graph, smiles, rna_local, rna_sequence, label = self._base_dataset[index]
        row = self.frame.iloc[index]
        return (
            graph,
            smiles,
            rna_local,
            rna_sequence,
            label,
            int(row["CompoundID"]),
            int(row["RNAID"]),
        )


def retrieval_collate(items: Sequence[Tuple[Any, ...]]) -> RetrievalBatch:
    """Collate pair rows with SMRTnet's released tokenizer/graph function."""
    if not items:
        raise ValueError("Cannot collate an empty retrieval batch")

    from smrtnet.utils import dgl_collate_func_ds

    original_items = [item[:5] for item in items]
    graph, compound_tokens, rna_local, rna_tokens, labels = (
        dgl_collate_func_ds(original_items)
    )
    return RetrievalBatch(
        graph=graph,
        compound_input_ids=torch.as_tensor(
            compound_tokens["input_ids"], dtype=torch.long
        ),
        compound_attention_mask=torch.as_tensor(
            compound_tokens["attention_mask"]
        ),
        rna_local=rna_local.float(),
        rna_input_ids=rna_tokens["input_ids"].long(),
        rna_attention_mask=rna_tokens["attention_mask"],
        labels=labels.long(),
        compound_ids=torch.tensor(
            [int(item[5]) for item in items], dtype=torch.long
        ),
        rna_ids=torch.tensor(
            [int(item[6]) for item in items], dtype=torch.long
        ),
    )


class CompoundBalancedBatchSampler(Sampler):
    """Sample positive and original-negative RNA pairs for each compound.

    Every compound is visited once per epoch. For each compound, a fixed number
    of positive and negative row indices is selected. Sampling is without
    replacement when enough rows exist and with replacement otherwise. This
    ensures that compound-to-RNA masked contrastive loss has both classes for
    every compound represented in a batch.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        compounds_per_batch: int = 2,
        positives_per_compound: int = 1,
        negatives_per_compound: int = 2,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        missing = [column for column in PREPARED_COLUMNS if column not in frame]
        if missing:
            raise ValueError(
                "CompoundBalancedBatchSampler requires prepared columns: "
                + ", ".join(missing)
            )
        for name, value in (
            ("compounds_per_batch", compounds_per_batch),
            ("positives_per_compound", positives_per_compound),
            ("negatives_per_compound", negatives_per_compound),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        self.compounds_per_batch = compounds_per_batch
        self.positives_per_compound = positives_per_compound
        self.negatives_per_compound = negatives_per_compound
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        frame = frame.reset_index(drop=True)
        positive_rows: Dict[int, List[int]] = {}
        negative_rows: Dict[int, List[int]] = {}
        for row_index, compound_id, label in frame.loc[
            :, ["CompoundID", "Label"]
        ].itertuples(index=True, name=None):
            target = positive_rows if str(label) == POSITIVE_LABEL else negative_rows
            target.setdefault(int(compound_id), []).append(int(row_index))

        compounds = sorted(set(positive_rows) & set(negative_rows))
        excluded = sorted(
            (set(positive_rows) | set(negative_rows)) - set(compounds)
        )
        if excluded:
            raise ValueError(
                f"{len(excluded)} compound(s) do not have both positive and "
                "negative rows"
            )
        if not compounds:
            raise ValueError("No compound has both positive and negative rows")

        self.compound_ids = compounds
        self.positive_rows = positive_rows
        self.negative_rows = negative_rows

    @property
    def batch_size(self) -> int:
        return self.compounds_per_batch * (
            self.positives_per_compound + self.negatives_per_compound
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.compound_ids) // self.compounds_per_batch
        return math.ceil(len(self.compound_ids) / self.compounds_per_batch)

    @staticmethod
    def _sample_rows(
        rows: Sequence[int], count: int, rng: random.Random
    ) -> List[int]:
        if len(rows) >= count:
            return rng.sample(list(rows), count)
        return [rng.choice(rows) for _ in range(count)]

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        compounds = list(self.compound_ids)
        rng.shuffle(compounds)

        for start in range(0, len(compounds), self.compounds_per_batch):
            selected = compounds[start : start + self.compounds_per_batch]
            if self.drop_last and len(selected) < self.compounds_per_batch:
                break

            batch = []
            for compound_id in selected:
                batch.extend(
                    self._sample_rows(
                        self.positive_rows[compound_id],
                        self.positives_per_compound,
                        rng,
                    )
                )
                batch.extend(
                    self._sample_rows(
                        self.negative_rows[compound_id],
                        self.negatives_per_compound,
                        rng,
                    )
                )
            rng.shuffle(batch)
            yield batch


def write_prepared_split(
    frame: pd.DataFrame,
    path: PathLike,
    overwrite: bool = False,
) -> Path:
    """Write a prepared split as a TSV with a header and stable IDs."""
    missing = [column for column in PREPARED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Prepared split is missing: " + ", ".join(missing))

    path = Path(path).expanduser().resolve()
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {path}. Pass overwrite=True to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.loc[:, list(PREPARED_COLUMNS)].to_csv(
        path, sep="\t", header=True, index=False
    )
    return path


def write_splits(
    splits: CompoundDisjointSplits,
    output_dir: PathLike,
    overwrite: bool = False,
) -> Dict[str, Path]:
    """Write train.tsv, validation.tsv, and test.tsv without partial overwrite."""
    output_dir = Path(output_dir).expanduser().resolve()
    paths = {
        name: output_dir / f"{name}.tsv" for name in splits.as_dict()
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Split output already exists: "
            + ", ".join(str(path) for path in existing)
        )

    return {
        name: write_prepared_split(frame, paths[name], overwrite=overwrite)
        for name, frame in splits.as_dict().items()
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Keep the original SMRTnet 0/1 pairs and create reproducible "
            "compound-disjoint train/validation/test splits."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    source = read_interactions(args.input)
    splits = compound_disjoint_split(
        source,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    paths = write_splits(splits, args.output_dir, overwrite=args.overwrite)

    print("Original SMRTnet labels retained; no negatives were generated.")
    for name, frame in splits.as_dict().items():
        counts = frame["Label"].value_counts()
        print(
            f"{name:10s}: compounds={frame['CompoundID'].nunique():3d}, "
            f"rows={len(frame):5d}, "
            f"positive={int(counts.get(POSITIVE_LABEL, 0)):4d}, "
            f"negative={int(counts.get(NEGATIVE_LABEL, 0)):5d}, "
            f"path={paths[name]}"
        )


if __name__ == "__main__":
    main()
