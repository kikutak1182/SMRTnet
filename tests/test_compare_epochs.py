import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rna_retrieval.evaluation import QueryRelevance
from retrieval.compare_epochs import (
    check_baseline, collect_features, evaluate_embeddings, load_checkpoint,
    parse_args, project_features, sha256,
)


class EpochComparisonTest(unittest.TestCase):
    def test_feature_capture_preserves_inference_and_singleton_projection(self):
        head = torch.nn.Linear(2, 2).eval()
        with torch.no_grad():
            head.weight.copy_(torch.eye(2))
            head.bias.zero_()
        items = [[1., 2.], [3., 1.], [2., 4.]]
        seen_outputs = []

        def encode(batch):
            with torch.inference_mode():
                seen_outputs.append(head(torch.tensor(batch)).numpy())

        features = collect_features(head, encode, items, 2, "toy")
        np.testing.assert_array_equal(features, np.asarray(items, dtype=np.float32))
        np.testing.assert_array_equal(np.concatenate(seen_outputs), features)
        result = project_features(head, features, 2)
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1.)
        self.assertEqual(len(head._forward_pre_hooks), 0)

    def test_feature_hook_is_removed_after_runtime_error(self):
        head = torch.nn.Linear(2, 2)

        def broken_encode(_batch):
            raise ValueError("invalid input")

        with self.assertRaisesRegex(ValueError, "invalid input"):
            collect_features(head, broken_encode, [[1., 2.]], 1, "toy")
        self.assertEqual(len(head._forward_pre_hooks), 0)

    def test_multi_positive_ranking_uses_entire_catalog(self):
        rna = np.array([[1., 0.], [0., 1.], [.8, .6]], dtype=np.float32)
        compound = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
        labels = [QueryRelevance("q1", frozenset({"r1", "r3"}), frozenset({"r2"})),
                  QueryRelevance("q2", frozenset({"r2"}), frozenset({"r1"}))]
        metrics, per_query = evaluate_embeddings(rna, compound, ["r1", "r2", "r3"], labels)
        self.assertEqual(metrics["num_candidates"], 3)
        self.assertEqual(metrics["recall@1"], .75)
        self.assertEqual(metrics["hit_rate@1"], 1.)
        self.assertEqual(metrics["recall@100"], 1.)
        self.assertEqual(metrics["mrr@500"], 1.)
        self.assertEqual(per_query[0]["positives_in_top100"], 2)
        with self.assertRaisesRegex(ValueError, "missing from index"):
            evaluate_embeddings(rna[:2], compound, ["r1", "r2"], labels)

    def test_checkpoint_backbone_and_split_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base.pt"
            base.write_bytes(b"trained backbone")
            checkpoint = Path(directory) / "projection.pt"
            config = {"projection_dim": 128, "projection_hidden_dim": 256,
                      "seed": 42, "train_fraction": .8, "validation_fraction": .1}
            payload = {**config, "base_checkpoint": str(base),
                       "rna_projection": {}, "compound_projection": {}}
            torch.save(payload, checkpoint)
            load_checkpoint(checkpoint, backbone_sha=sha256(base), reference=config, base_cache={})
            with self.assertRaisesRegex(ValueError, "different backbone"):
                load_checkpoint(checkpoint, backbone_sha="0" * 64, reference=config, base_cache={})
            with self.assertRaisesRegex(ValueError, "Incompatible seed"):
                load_checkpoint(checkpoint, backbone_sha=sha256(base), reference={**config, "seed": 1}, base_cache={})

    def test_existing_epoch20_metrics_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "metrics.json"
            reference.write_text(json.dumps({"recall@100": .2, "num_candidates": 6129}))
            check_baseline({"recall@100": .2, "num_candidates": 6129}, reference)
            with self.assertRaisesRegex(ValueError, "baseline differs"):
                check_baseline({"recall@100": .3, "num_candidates": 6129}, reference)

    def test_defaults_select_recall100_and_include_all_epochs(self):
        args = parse_args([])
        self.assertEqual(args.selection_metric, "recall@100")
        self.assertEqual(args.epochs, [1, 3, 5, 10, 20])


if __name__ == "__main__":
    unittest.main()
