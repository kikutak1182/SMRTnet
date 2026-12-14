"""Label-independent reassignment of complete cropped structures to RNA inputs.

Preserve sequences, positions, catalogue IDs and the exact structure multiset.
Rebuild every structure-derived local feature/edge. The frozen SMRTnet features
are intentionally unchanged: this control concerns the added local branch only.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from retrieval.local_graph import build_graph, catalogue_digest


def structure_permutation(structures, seed):
    groups = defaultdict(list)
    for i, structure in enumerate(structures):
        groups[structure].append(i)
    largest = max(map(len, groups.values()))
    if largest * 2 > len(structures):
        raise ValueError("Cannot change every structure while preserving this multiset")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261026, 31]))
    keys = list(groups)
    rng.shuffle(keys)
    order = np.concatenate([rng.permutation(groups[key]) for key in keys])
    shift = int(rng.integers(largest, len(structures) - largest + 1))
    donor = np.empty(len(order), dtype=np.int64)
    donor[order] = np.roll(order, shift)
    if any(structures[i] == structures[int(j)] for i, j in enumerate(donor)):
        raise ValueError("Structure reassignment left an unchanged structure")
    return donor


def catalogue_rows(frame):
    return [(int(i), s, d) for i, s, d in frame.drop_duplicates("RNAID").sort_values("RNAID")
            [["RNAID", "Sequence", "Structure"]].itertuples(index=False, name=None)]


def build_shuffle_cache(frame, path, seed):
    rows = catalogue_rows(frame)
    structures = [d for _, _, d in rows]
    donor = structure_permutation(structures, seed)
    graphs = []
    for (rid, sequence, original), j in zip(rows, donor):
        g = build_graph(sequence, structures[int(j)], rid)
        g.original_structure = original
        g.structure_donor_rna_id = rows[int(j)][0]
        graphs.append(g)
    payload = dict(format="local_structure_shuffle_v1", seed=seed,
                   catalogue_sha256=catalogue_digest(rows), donor_positions=donor.tolist(), graphs=graphs,
                   policy="Fixed label-independent structure derangement per seed; local graph only; backbone unchanged")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    mapping = [dict(rna_id=rid, donor_rna_id=rows[int(j)][0], original_structure=original,
                    shuffled_structure=structures[int(j)]) for (rid, _, original), j in zip(rows, donor)]
    path.with_suffix(".mapping.json").write_text(json.dumps(mapping, indent=2)+"\n")
    return payload


def load_shuffle_cache(frame, path, seed):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    rows = catalogue_rows(frame)
    if (payload["format"] != "local_structure_shuffle_v1" or payload["seed"] != seed
            or payload["catalogue_sha256"] != catalogue_digest(rows)):
        raise ValueError("Shuffle cache identity mismatch")
    donor = structure_permutation([d for _, _, d in rows], seed)
    if payload["donor_positions"] != donor.tolist() or len(payload["graphs"]) != len(rows):
        raise ValueError("Shuffle mapping changed")
    for (rid, sequence, original), j, graph in zip(rows, donor, payload["graphs"]):
        if (int(graph.rna_id), graph.sequence, graph.original_structure, graph.structure) != (
                rid, sequence, original, rows[int(j)][2]):
            raise ValueError("Shuffled graph does not match frozen mapping")
    return payload
