import unittest

import numpy as np
import torch
from torch import nn
from smrtnet.model import AttentionBlock
from rna_retrieval.evaluation import QueryRelevance

from retrieval.cv1_step3 import oracle_top100, ranking_metrics
from retrieval.reranker import SMRTnetFusionHead, rerank_candidates, score_catalog


class CandidateRerankingTest(unittest.TestCase):
    def test_only_candidates_are_reordered_and_ties_preserve_search_order(self):
        candidates = np.array([[3, 1, 4], [4, 0, 2]])
        # Highest scoring RNA 5 is outside both candidate lists.
        scores = np.array([[1., 2., 8., 0., 2., 100.], [3., 7., 4., 0., 1., 100.]])
        result = rerank_candidates(candidates, scores)
        np.testing.assert_array_equal(result, [[1, 4, 3], [2, 0, 4]])
        np.testing.assert_array_equal(np.sort(result), np.sort(candidates))
        np.testing.assert_array_equal(candidates, [[3, 1, 4], [4, 0, 2]])

    def test_rejects_invalid_catalog_indices_and_scores(self):
        cases = [([[1, 1]], [[0., 1.]], ValueError),
                 ([[-1]], [[0., 1.]], ValueError),
                 ([[2]], [[0., 1.]], ValueError),
                 ([[0.5]], [[0., 1.]], TypeError),
                 ([[0]], [[float('nan')]], ValueError),
                 ([[0], [1]], [[0., 1.]], ValueError)]
        for candidates, scores, error in cases:
            with self.subTest(candidates=candidates), self.assertRaises(error):
                rerank_candidates(candidates, scores)

    def test_actual_top100_oracle_caps_positive_count_at_100(self):
        ids = [str(index) for index in range(600)]
        truth = [QueryRelevance('many', frozenset(ids[:200]), frozenset())]
        candidates = np.arange(500)[None, :]
        self.assertEqual(oracle_top100(candidates, ids, truth), .5)
        self.assertEqual(ranking_metrics(candidates, ids, truth)['recall@500'], 1.)

    def test_known_positive_can_move_into_top100_but_top500_recall_is_fixed(self):
        ids = [str(index) for index in range(600)]
        truth = [QueryRelevance('q', frozenset({'400', '550'}), frozenset())]
        candidates = np.arange(500)[None, :]
        scores = np.zeros((1, 600))
        scores[0, 400], scores[0, 550] = 10., 20.
        before = ranking_metrics(candidates, ids, truth)
        after = ranking_metrics(rerank_candidates(candidates, scores), ids, truth)
        self.assertEqual(before['recall@100'], 0.)
        self.assertEqual(after['recall@100'], .5)
        self.assertEqual(before['recall@500'], after['recall@500'])
        self.assertEqual(after['hit_rate@100'], 1.)


class CachedFusionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        # Original attention implementation, without loading expensive encoders.
        backbone = nn.Module()
        for index in range(1, 8):
            dimension = 128 if index <= 4 else (512 if index == 5 else 256)
            setattr(backbone, f'attentionBlock{index}', AttentionBlock(dimension, 8, .1))
        for index in range(5, 11):
            setattr(backbone, f'LN{index}', nn.LayerNorm(128 if index <= 8 else 256))
        backbone.BN = nn.BatchNorm1d(512)
        backbone.dropout = nn.Dropout(.2)
        backbone.fc = nn.ModuleList([nn.Linear(512, 64), nn.Linear(64, 1)])
        self.head = SMRTnetFusionHead(backbone)
        self.rna = torch.randn(7, 256)
        self.compound = torch.randn(7, 256)

    def test_inference_is_batch_independent_and_preserves_pair_order(self):
        with torch.inference_mode():
            batched = self.head(self.rna, self.compound)
            single = torch.cat([self.head(r[None, :], c[None, :])
                                for r, c in zip(self.rna, self.compound)])
            reverse = self.head(self.rna.flip(0), self.compound.flip(0)).flip(0)
        torch.testing.assert_close(batched, single)
        torch.testing.assert_close(batched, reverse)
        self.assertTrue(all(not parameter.requires_grad for parameter in self.head.parameters()))

    def test_constants_move_with_module_without_new_checkpoint_keys(self):
        state = self.head.state_dict()
        self.assertFalse(any(name.endswith('scale') for name in state))
        self.head.to(dtype=torch.float64)
        for index in range(1, 8):
            self.assertEqual(getattr(self.head, f'attentionBlock{index}').scale.dtype, torch.float64)
        self.head.load_state_dict(state, strict=True)

    def test_training_or_misaligned_features_are_rejected(self):
        with self.assertRaises(ValueError):
            self.head(self.rna, self.compound[:1])
        self.head.train()
        with self.assertRaisesRegex(RuntimeError, 'inference-only'):
            self.head(self.rna, self.compound)

    def test_catalog_scoring_matches_direct_paired_inference(self):
        scores = score_catalog(self.head, self.rna.numpy(), self.compound[:2].numpy(), batch_size=3)
        with torch.inference_mode():
            reference = np.stack([self.head(self.rna, compound.expand(7, -1)).numpy()
                                  for compound in self.compound[:2]])
        np.testing.assert_allclose(scores, reference, atol=1e-6, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
