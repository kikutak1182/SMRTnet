import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from retrieval.cv1_baseline import CachedProjectionModel, cached_loss_step, validation_relevance
from retrieval.dataset import (
    InteractionIndex, prepare_interaction_dataset, read_interactions, released_cv_split,
)


def toy_data():
    rows = []
    for smiles in ("C", "CC", "CCC"):
        rows.extend([(smiles, "A" * 31, "." * 31, "1"),
                     (smiles, "C" * 31, "." * 31, "0")])
    return pd.DataFrame(rows, columns=["SMILES", "Sequence", "Structure", "Label"])


class ReleasedCVBaselineTest(unittest.TestCase):
    def test_real_cv1_lists_preserve_global_ids_and_all_pairs(self):
        root = Path(__file__).resolve().parents[1]
        source = read_interactions(root / "data/SMRTnet_data.txt")
        prepared = prepare_interaction_dataset(source)
        splits = released_cv_split(source)
        self.assertEqual([part.CompoundID.nunique() for part in splits.as_dict().values()], [237, 55, 49])
        rebuilt = pd.concat(splits.as_dict().values()).sort_values(["CompoundID", "RNAID"]).reset_index(drop=True)
        expected = prepared.sort_values(["CompoundID", "RNAID"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(rebuilt, expected)
        for name, suffix in (("train", "train"), ("validation", "valid"), ("test", "test")):
            listed = set((root / "dataset_cv_best" / f"smi_{suffix}1.txt").read_text().splitlines())
            self.assertEqual(set(splits.as_dict()[name].SMILES), listed)

    def test_released_lists_reject_leakage_missing_extra_and_duplicates(self):
        cases = [
            ({"train": "C\nCC\n", "valid": "CC\n", "test": "CCC\n"}, "leakage"),
            ({"train": "C\n", "valid": "CC\n", "test": "CCCC\n"}, "exactly cover"),
            ({"train": "C\nC\n", "valid": "CC\n", "test": "CCC\n"}, "Duplicate"),
            ({"train": "C\n", "valid": " CC\n", "test": "CCC\n"}, "malformed"),
        ]
        for contents, error in cases:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory:
                for name, text in contents.items():
                    (Path(directory) / f"smi_{name}1.txt").write_text(text)
                with self.assertRaisesRegex(ValueError, error):
                    released_cv_split(toy_data(), directory)

    def test_training_masks_exclude_validation_and_test_relationships(self):
        prepared = prepare_interaction_dataset(toy_data())
        train = prepared[prepared.CompoundID == 0].reset_index(drop=True)
        index = InteractionIndex(train)
        compounds = torch.tensor([0, 1, 2])
        rnas = torch.tensor([0, 1])
        self.assertTrue(index.positive_mask(compounds, rnas)[0, 0])
        self.assertTrue(index.negative_mask(compounds, rnas)[0, 1])
        self.assertFalse(index.positive_mask(compounds, rnas)[1:].any())
        self.assertFalse(index.negative_mask(compounds, rnas)[1:].any())

    def test_cached_training_updates_heads_but_not_frozen_features(self):
        torch.manual_seed(42)
        model = CachedProjectionModel(torch.nn.Linear(2, 3), torch.nn.Linear(2, 3), .07)
        prepared = prepare_interaction_dataset(toy_data())
        train = prepared[prepared.CompoundID == 0].reset_index(drop=True)
        rna = torch.tensor([[1., 0.], [0., 1.]])
        compound = torch.tensor([[.5, .8]])
        before_features = rna.clone()
        before_weights = model.rna_projection.weight.detach().clone()
        index = InteractionIndex(train)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        loss = cached_loss_step(model, train, [0, 1], rna, compound, torch.tensor([0, -1, -1]), index)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before_weights, model.rna_projection.weight))
        self.assertTrue(torch.equal(before_features, rna))
        self.assertIsNone(rna.grad)
        self.assertIsNone(compound.grad)

    def test_validation_retains_all_positive_labels_and_query_order(self):
        prepared = prepare_interaction_dataset(toy_data())
        validation = prepared[prepared.CompoundID != 0].sample(frac=1., random_state=2)
        ids, labels = validation_relevance(validation)
        self.assertEqual(ids, [1, 2])
        self.assertEqual([row.compound_id for row in labels], ["compound_000001", "compound_000002"])
        self.assertEqual(labels[0].positive_rna_ids, frozenset({"rna_000000"}))
        self.assertEqual(labels[0].negative_rna_ids, frozenset({"rna_000001"}))


if __name__ == "__main__":
    unittest.main()
