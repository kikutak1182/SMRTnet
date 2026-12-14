"""Check catalogue identity and FAISS row-to-ID alignment without model weights."""

import csv
import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from experiments.ann_accuracy.rna_scale_ann import quality, search
from retrieval.dataset import SOURCE_COLUMNS, prepare_interaction_dataset


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "search"


def read_candidates():
    with (FIXTURE / "candidates.tsv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_same_sequence_with_two_structures_gets_two_stable_ids():
    rows = read_candidates()
    interactions = pd.DataFrame(
        [("CO", row["sequence"], row["structure"], "1") for row in rows],
        columns=SOURCE_COLUMNS,
    )
    identity = ["Sequence", "Structure", "RNAID"]
    prepared = prepare_interaction_dataset(interactions)
    shuffled = prepare_interaction_dataset(interactions.iloc[::-1])

    shared_sequence = rows[0]["sequence"]
    matching = prepared[prepared.Sequence == shared_sequence]
    assert matching.Structure.nunique() == matching.RNAID.nunique() == 2
    pd.testing.assert_frame_equal(
        prepared[identity].sort_values("RNAID").reset_index(drop=True),
        shuffled[identity].sort_values("RNAID").reset_index(drop=True),
    )


def test_flat_and_ivf_preserve_rankings_and_record_ids(tmp_path):
    rows = read_candidates()
    expected = json.loads((FIXTURE / "expected.json").read_text(encoding="utf-8"))
    vectors = np.array([(row["x"], row["y"]) for row in rows], dtype=np.float32)
    ids = [row["rna_id"] for row in rows]
    queries = np.array([row["query_embedding"] for row in expected], dtype=np.float32)

    # Supply enough synthetic training rows for two IVF lists. Their scores
    # for both fixture queries are nonpositive, below either expected hit.
    angles = np.linspace(np.pi, 1.5 * np.pi, 80, dtype=np.float32)
    background = np.column_stack((np.cos(angles), np.sin(angles)))
    vectors = np.concatenate((vectors, background))
    ids.extend(f"background_{index}" for index in range(len(background)))

    flat = faiss.IndexFlatIP(2)
    flat.add(vectors)
    positions, scores = search(flat, queries, 2)
    assert np.array(ids)[positions].tolist() == [row["top_ids"] for row in expected]
    np.testing.assert_allclose(scores, [row["scores"] for row in expected], atol=1e-6)

    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(2), 2, 2, faiss.METRIC_INNER_PRODUCT)
    ivf.cp.seed = 42
    ivf.train(vectors)
    ivf.add(vectors)
    ivf.nprobe = ivf.nlist
    path = tmp_path / "index.faiss"
    faiss.write_index(ivf, str(path))
    restored = faiss.read_index(str(path))
    retrieved, retrieved_scores = search(restored, queries, 2)
    assert restored.nprobe == restored.nlist
    assert quality(positions, retrieved)["mean"] == 1.0
    np.testing.assert_array_equal(retrieved, positions)
    np.testing.assert_allclose(retrieved_scores, scores, atol=1e-6)
