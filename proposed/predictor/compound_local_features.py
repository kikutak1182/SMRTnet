"""Label-independent atom groups, in the exact atom order used by the runtime.

BRICS removes bonds without adding dummy atoms; original heavy-atom identities
are retained. SMARTS Chemical Features may overlap and need not cover all atoms.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import BRICS, ChemicalFeatures
import torch

FDEF = Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"
FAMILIES = ("Donor", "Acceptor", "NegIonizable", "PosIonizable", "ZnBinder",
            "Aromatic", "Hydrophobe", "LumpedHydrophobe", "Fallback")


@lru_cache(maxsize=1)
def feature_factory():
    factory = ChemicalFeatures.BuildFeatureFactory(str(FDEF))
    if set(factory.GetFeatureFamilies()) != set(FAMILIES[:-1]):
        raise ValueError("Unexpected Chemical Feature families")
    return factory


def runtime_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid compound SMILES: {smiles}")
    # Match dgllife 0.3.x mol_to_graph literally. This is a renumbering list,
    # not argsort(CanonicalRankAtoms); applying a different order corrupts groups.
    order = list(Chem.CanonicalRankAtoms(mol))
    return Chem.RenumberAtoms(mol, order), order


def group_definition(smiles):
    mol, order = runtime_molecule(smiles)
    cut = Chem.RWMol(mol)
    cuts = sorted({tuple(sorted(map(int, pair))) for pair, _ in BRICS.FindBRICSBonds(mol)})
    for a, b in cuts:
        cut.RemoveBond(a, b)
    brics = sorted([sorted(map(int, group)) for group in Chem.GetMolFrags(cut.GetMol(), asMols=False)], key=lambda x:x[0])
    if sorted(i for group in brics for i in group) != list(range(mol.GetNumAtoms())):
        raise ValueError("BRICS groups must partition original atoms exactly")
    features = {}
    for feature in feature_factory().GetFeaturesForMol(mol):
        family = feature.GetFamily()
        atoms = tuple(sorted(map(int, feature.GetAtomIds())))
        features.setdefault((family, atoms), set()).add(feature.GetType())
    groups = [dict(family=family, family_index=FAMILIES.index(family), atoms=list(atoms), types=sorted(types))
              for (family, atoms), types in sorted(features.items())]
    fallback = not groups
    if fallback:
        groups = [dict(family="Fallback", family_index=8, atoms=list(range(mol.GetNumAtoms())), types=[])]
    matched = set(i for group in groups for i in group["atoms"]) if not fallback else set()
    return dict(smiles=smiles, atom_order=order, atoms=mol.GetNumAtoms(), brics=brics, brics_cuts=cuts,
                smarts=groups, smarts_fallback=fallback, smarts_coverage=len(matched)/mol.GetNumAtoms(),
                smarts_memberships=sum(len(g["atoms"]) for g in groups),
                canonical_runtime_smiles=Chem.MolToSmiles(mol))


def raw_tokens(atoms, definition):
    if atoms.ndim != 2 or len(atoms) != definition["atoms"] or not torch.isfinite(atoms).all():
        raise ValueError("Atom embeddings do not match atom groups")
    return {
        "atom": atoms,
        "brics": torch.stack([atoms[group].mean(0) for group in definition["brics"]]),
        "smarts": torch.stack([atoms[group["atoms"]].mean(0) for group in definition["smarts"]]),
    }


class TokenBatch:
    def __init__(self, values, mask, families):
        self.values, self.mask, self.families = values, mask, families
        if values.ndim != 3 or mask.shape != values.shape[:2] or families.shape != (*mask.shape, len(FAMILIES)):
            raise ValueError("Invalid padded token batch")
        if not bool(mask.any(-1).all()):
            raise ValueError("Every compound needs at least one local token")

    def to(self, device):
        return TokenBatch(self.values.to(device), self.mask.to(device), self.families.to(device))

    def subset(self, indices):
        return TokenBatch(self.values[indices], self.mask[indices], self.families[indices])

    @classmethod
    def from_cache(cls, payload, kind):
        sequences = payload["tokens"][kind]
        maximum, width = max(map(len, sequences)), sequences[0].shape[1]
        values = torch.zeros(len(sequences), maximum, width)
        mask = torch.zeros(len(sequences), maximum, dtype=torch.bool)
        families = torch.zeros(len(sequences), maximum, len(FAMILIES))
        for i, seq in enumerate(sequences):
            values[i, :len(seq)] = seq
            mask[i, :len(seq)] = True
            if kind == "smarts":
                for j, group in enumerate(payload["definitions"][i]["smarts"]):
                    families[i, j, group["family_index"]] = 1
        return cls(values, mask, families)
