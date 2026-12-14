"""Window-aware RNA graphs. No external pair or pseudoknot is invented.

Unmatched parentheses are retained as node features. Only for the forgi motif
proxy are they replaced by dots; the raw structure is always kept in the cache.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data, Batch

MOTIFS = "sh imft".replace(" ", "")  # stem, hairpin, interior, multiloop, ends
FEATURE_DIM = 4 + len(MOTIFS) + 1 + 3
CACHE_VERSION = 1


def parse_window(sequence, structure, expected_length=31, boundary_policy="window"):
    if len(sequence) != len(structure) or not sequence:
        raise ValueError("Sequence/structure lengths must be equal and nonzero")
    if expected_length is not None and len(sequence) != expected_length:
        raise ValueError(f"Expected {expected_length} nucleotides")
    if set(sequence) - set("AUCG") or set(structure) - set("()."):
        raise ValueError("Unsupported bases or structure symbols (including pseudoknots)")
    if boundary_policy not in ("window", "strict"):
        raise ValueError("Unknown boundary policy")
    stack, pairs, unmatched = [], [], []
    for i, symbol in enumerate(structure):
        if symbol == "(":
            stack.append(i)
        elif symbol == ")":
            if stack:
                pairs.append((stack.pop(), i))
            else:
                unmatched.append(i)
    unmatched = sorted(unmatched + stack)
    if unmatched and boundary_policy == "strict":
        raise ValueError("Unbalanced dot-bracket; use the explicit window policy for cropped RNA")
    proxy = list(structure)
    for i in unmatched:
        proxy[i] = "."
    return pairs, unmatched, "".join(proxy)


def build_graph(sequence, structure, rna_id=0, expected_length=31, boundary_policy="window"):
    from forgi.graph.bulge_graph import BulgeGraph
    pairs, unmatched, proxy = parse_window(sequence, structure, expected_length, boundary_policy)
    bg = BulgeGraph.from_dotbracket(proxy, seq=sequence, dissolve_length_one_stems=False)
    n = len(sequence)
    center = n // 2  # zero-based position 15 for 31 nt
    element = bg.get_elem(center + 1)
    elements = {element, *bg.edges[element]}
    positions = {i - 1 for elem in elements for i in bg.define_residue_num_iterator(elem)}
    if center not in positions or any(i < 0 or i >= n for i in positions):
        raise ValueError("Invalid forgi local mask")
    x = torch.zeros(n, FEATURE_DIM)
    for i, base in enumerate(sequence):
        x[i, "AUCG".index(base)] = 1
        x[i, 4 + MOTIFS.index(bg.get_elem(i + 1)[0])] = 1
        x[i, 4 + len(MOTIFS)] = (i - center) / max(center, 1)
        # raw dot / open / close; pairedness and cropped endpoints remain visible
        x[i, 5 + len(MOTIFS) + ".()".index(structure[i])] = 1
    # Explicit unresolved-pair status is distinct from a truly unpaired dot.
    unresolved = torch.zeros(n, dtype=torch.bool)
    unresolved[unmatched] = True
    x = torch.cat((x, unresolved.float()[:, None]), dim=1)
    edges = [(i, i + 1, 0) for i in range(n - 1)]
    edges += [(i + 1, i, 1) for i in range(n - 1)]
    edges += [(a, b, 2) for a, b in pairs] + [(b, a, 2) for a, b in pairs]
    edge_index = torch.tensor([(a, b) for a, b, _ in edges], dtype=torch.long).reshape(-1, 2).T.contiguous()
    mask = torch.zeros(n, dtype=torch.bool)
    mask[sorted(positions)] = True
    return Data(x=x, edge_index=edge_index,
                edge_type=torch.tensor([r for _, _, r in edges], dtype=torch.long),
                local_mask=mask, unresolved_mask=unresolved, rna_id=int(rna_id),
                sequence=sequence, structure=structure, motif_proxy=proxy,
                center_motif=element[0], boundary_censored=bool(unmatched))


def catalogue_digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def build_cache(frame, path):
    rows = list(frame.drop_duplicates("RNAID").sort_values("RNAID")
                [["RNAID", "Sequence", "Structure"]].itertuples(index=False, name=None))
    rows = [(int(i), s, d) for i, s, d in rows]
    graphs = [build_graph(s, d, i) for i, s, d in rows]
    from importlib.metadata import version
    payload = dict(version=CACHE_VERSION, catalogue_sha256=catalogue_digest(rows),
                   forgi_version=version("forgi"), graphs=graphs,
                   policy="window: unmatched retained, forgi uses dot proxy, one-base stems retained")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload


def load_cache(path, frame):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    rows = [(int(i), s, d) for i, s, d in frame.drop_duplicates("RNAID").sort_values("RNAID")
            [["RNAID", "Sequence", "Structure"]].itertuples(index=False, name=None)]
    if payload["version"] != CACHE_VERSION or payload["catalogue_sha256"] != catalogue_digest(rows):
        raise ValueError("Graph cache version or RNA identity mismatch")
    if [(int(g.rna_id), g.sequence, g.structure) for g in payload["graphs"]] != rows:
        raise ValueError("Graph cache contents do not match RNA identities")
    return payload


@dataclass
class DenseGraphs:
    x: torch.Tensor
    adjacency: torch.Tensor
    motif_mask: torch.Tensor
    window_mask: torch.Tensor

    @classmethod
    def from_graphs(cls, graphs, radius=5):
        lengths = {g.num_nodes for g in graphs}
        if len(lengths) != 1:
            raise ValueError("Dense batching requires equal lengths; use PyG for variable lengths")
        n = lengths.pop()
        adjacency = torch.zeros(len(graphs), 3, n, n)
        for k, g in enumerate(graphs):
            adjacency[k, g.edge_type, g.edge_index[1], g.edge_index[0]] = 1
        adjacency /= adjacency.sum(-1, keepdim=True).clamp_min(1)
        window = (torch.arange(n) - n // 2).abs() <= radius
        return cls(torch.stack([g.x for g in graphs]), adjacency,
                   torch.stack([g.local_mask for g in graphs]), window.expand(len(graphs), -1).clone())

    def to(self, device):
        return DenseGraphs(*(v.to(device) for v in (self.x, self.adjacency, self.motif_mask, self.window_mask)))

    def subset(self, indices):
        return DenseGraphs(*(v[indices] for v in (self.x, self.adjacency, self.motif_mask, self.window_mask)))
