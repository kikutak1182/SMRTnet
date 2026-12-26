"""Reusable landmark transforms for independent raw-input encoding at inference.

The objects cache only fixed centre features. Neither stores query inputs or
query-to-query similarities. Feature order and scales match dual_landmarks.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as fg

from retrieval.multiview_compound import _properties
from retrieval.multiview_rna import rna_features


def _molecule(smiles, row):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid compound SMILES at row {row}")
    props = np.asarray(_properties(mol))
    if not np.isfinite(props).all():
        raise ValueError("Nonfinite compound descriptor")
    return mol, props


class FastCompoundBasis:
    """Encode a batch of SMILES against fixed chemistry centres in linear space."""

    def __init__(self, centres):
        prepared = [_molecule(s, i) for i, s in enumerate(centres)]
        if not prepared:
            raise ValueError("Empty compound basis")
        self._properties = np.stack([p for _, p in prepared])
        # Keep generator parameters in sync with multiview_compound.compound_kernels.
        self._generators = (
            fg.GetMorganGenerator(radius=2, includeChirality=True),
            fg.GetMorganGenerator(radius=2, includeChirality=True,
                                  atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen()),
            fg.GetAtomPairGenerator(includeChirality=True),
            fg.GetRDKitFPGenerator(maxPath=6, numBitsPerFeature=1),
        )
        self._fingerprints = [[gen.GetSparseCountFingerprint(m) for m, _ in prepared]
                              for gen in self._generators]
        self._empty = {j: np.array([fp.GetTotalVal() == 0 for fp in self._fingerprints[j]])
                       for j in (2, 3)}

    def __call__(self, smiles):
        """Return float32 [batch, number of centres, 5], preserving centre order."""
        smiles = list(smiles)
        if not smiles:
            raise ValueError("Empty compound inputs")
        out = np.empty((len(smiles), len(self._properties), 5), dtype=np.float32)
        for i, smi in enumerate(smiles):
            mol, props = _molecule(smi, i)
            for j, gen in enumerate(self._generators):
                fp = gen.GetSparseCountFingerprint(mol)
                out[i, :, j] = DataStructs.BulkTanimotoSimilarity(fp, self._fingerprints[j])
                # When both descriptors have no pairs or paths, use Morgan.
                if j in self._empty and not fp.GetTotalVal():
                    empty = self._empty[j]
                    out[i, empty, j] = out[i, empty, 0]
            distance = np.abs(props - self._properties).mean(axis=1)
            out[i, :, 4] = np.exp(-distance)
        return out


class FastRNABasis:
    """Cache sparse centre features and pool similarities over ordered RNA bags."""

    _views = ("seq_pos", "joint_pos", "seq_kmer", "joint_kmer", "struct_kmer", "center")

    def __init__(self, bags):
        bags = [[tuple(row) for row in bag] for bag in bags]
        if not bags or not all(bags):
            raise ValueError("Empty RNA basis or bag")
        unique = sorted({row for bag in bags for row in bag})
        index = {row: i for i, row in enumerate(unique)}
        # Deduplicate feature extraction while retaining multiplicity in the sums.
        self._cols = np.array([index[row] for bag in bags for row in bag])
        self._offsets = np.cumsum([0] + [len(bag) for bag in bags[:-1]])
        centres = rna_features(unique)
        self._kernels = [centres[name].T.tocsr() for name in self._views]

    def __call__(self, rnas, block_size=256):
        """Return float32 [batch, number of bags, 12] with bounded dot-product blocks."""
        rnas = list(rnas)
        if not rnas or block_size <= 0:
            raise ValueError("Empty RNA inputs or nonpositive block size")
        result = np.empty((len(rnas), len(self._offsets), 12), dtype=np.float32)
        for start in range(0, len(rnas), block_size):
            features = rna_features(rnas[start:start + block_size])
            out = result[start:start + block_size]
            for j, name in enumerate(self._views):
                sim = (features[name] @ self._kernels[j]).toarray()
                np.clip(sim, 0, 1, out=sim)
                edges = np.ascontiguousarray(sim[:, self._cols])
                out[:, :, j] = np.maximum.reduceat(edges, self._offsets, axis=1)
                mass = np.add.reduceat(edges**8, self._offsets, axis=1)
                out[:, :, j + 6] = np.log1p(8 * mass) / 3
        return result
