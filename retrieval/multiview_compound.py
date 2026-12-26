"""Independent, label-free compound similarities in input SMILES order."""

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator as fg
from rdkit.Chem import rdMolDescriptors as desc


def _count_tanimoto(molecules, generator, fallback=None):
    """Count intersection over union, without folding hashes to a short bit vector."""
    fps = [generator.GetSparseCountFingerprint(mol) for mol in molecules]
    kernel = np.eye(len(fps), dtype=np.float32)
    for i, fp in enumerate(fps):
        kernel[:i, i] = kernel[i, :i] = DataStructs.BulkTanimotoSimilarity(fp, fps[:i])
    # Single atoms have neither paths nor atom pairs. Compare their environments.
    if fallback is not None:
        empty = [i for i, fp in enumerate(fps) if not fp.GetTotalVal()]
        kernel[np.ix_(empty, empty)] = fallback[np.ix_(empty, empty)]
    return kernel


def _properties(mol):
    """Fixed feature scales so adding held-out molecules cannot change similarities."""
    return (
        Descriptors.MolWt(mol) / 100,
        Crippen.MolLogP(mol) / 1.5,
        desc.CalcTPSA(mol) / 40,
        Chem.GetFormalCharge(mol),
        desc.CalcNumHBD(mol) / 2,
        desc.CalcNumHBA(mol) / 3,
        desc.CalcNumRotatableBonds(mol) / 3,
        desc.CalcNumAromaticRings(mol),
        desc.CalcFractionCSP3(mol) / 0.25,
    )


def compound_kernels(smiles) -> dict[str, np.ndarray]:
    """Four sparse count Tanimoto views and one Laplacian descriptor kernel."""
    molecules = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid compound SMILES at row {i}")
        molecules.append(mol)
    if not molecules:
        raise ValueError("Empty compound catalogue")

    morgan = fg.GetMorganGenerator(radius=2, includeChirality=True)
    features = fg.GetMorganGenerator(
        radius=2, includeChirality=True, atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen()
    )
    pairs = fg.GetAtomPairGenerator(includeChirality=True)
    paths = fg.GetRDKitFPGenerator(maxPath=6, numBitsPerFeature=1)
    properties = np.asarray([_properties(mol) for mol in molecules])
    if not np.isfinite(properties).all():
        raise ValueError("Nonfinite compound descriptor")
    distance = np.abs(properties[:, None, :] - properties[None, :, :]).mean(axis=2)
    local = _count_tanimoto(molecules, morgan)
    return {
        "morgan": local,
        "feature_morgan": _count_tanimoto(molecules, features),
        "atom_pair": _count_tanimoto(molecules, pairs, local),
        "path": _count_tanimoto(molecules, paths, local),
        "physchem": np.exp(-distance).astype(np.float32),
    }
