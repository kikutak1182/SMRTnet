import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from retrieval.compare_epochs import sha256
from retrieval.cv1_baseline import load_feature_cache
from retrieval.losses import masked_per_positive_info_nce
from retrieval.train import masked_multi_positive_info_nce


class PerPositiveLossTest(unittest.TestCase):
    def test_one_positive_matches_existing_loss_and_gradient(self):
        positives = torch.tensor([[True, False, False], [False, True, False]])
        negatives = torch.tensor([[False, True, False], [True, False, True]])
        for loss_fn in (masked_multi_positive_info_nce, masked_per_positive_info_nce):
            logits = torch.tensor([[2., -1., 99.], [.5, -.2, 1.]], dtype=torch.float64, requires_grad=True)
            loss = loss_fn(logits, positives, negatives)
            loss.backward()
            if loss_fn is masked_multi_positive_info_nce:
                expected_loss, expected_grad = loss.detach(), logits.grad.clone()
            else:
                torch.testing.assert_close(loss, expected_loss, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(logits.grad, expected_grad, rtol=1e-12, atol=1e-12)

    def test_weak_positive_keeps_gradient_when_another_positive_is_easy(self):
        positives = torch.tensor([[True, True, False]])
        negatives = ~positives
        gradients = []
        for loss_fn in (masked_multi_positive_info_nce, masked_per_positive_info_nce):
            logits = torch.tensor([[10., -10., 0.]], dtype=torch.float64, requires_grad=True)
            loss_fn(logits, positives, negatives).backward()
            gradients.append(logits.grad[0, 1].item())
        self.assertLess(abs(gradients[0]), 1e-10)
        self.assertLess(gradients[1], -.49)

    def test_each_positive_competes_only_with_negatives(self):
        logits = torch.tensor([[2., -1., .3, 1.2]], dtype=torch.float64)
        positives = torch.tensor([[True, True, False, False]])
        negatives = ~positives
        reference = torch.stack([torch.logsumexp(torch.cat([logits[0, p:p+1], logits[0, 2:]]), 0) - logits[0, p]
                                 for p in (0, 1)]).mean()
        torch.testing.assert_close(masked_per_positive_info_nce(logits, positives, negatives), reference)

    def test_unknown_scores_have_no_loss_or_gradient_effect(self):
        positive = torch.tensor([[True, False, False]])
        negative = torch.tensor([[False, True, False]])
        logits = torch.tensor([[1., .5, float('nan')]], requires_grad=True)
        loss = masked_per_positive_info_nce(logits, positive, negative)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(logits.grad[0, 2].item(), 0.)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_compounds_have_equal_weight_despite_positive_counts(self):
        positives = torch.tensor([[True, False, False, False], [True, True, True, False]])
        negatives = torch.tensor([[False, False, False, True], [False, False, False, True]])
        logits = torch.zeros((2, 4), requires_grad=True)
        loss = masked_per_positive_info_nce(logits, positives, negatives)
        torch.testing.assert_close(loss, torch.tensor(np.log(2), dtype=torch.float32))
        loss.backward()
        torch.testing.assert_close(logits.grad[0, 0], logits.grad[1, :3].sum())

    def test_extreme_scores_are_finite_and_invalid_rows_are_skipped(self):
        logits = torch.tensor([[-1000., 1000.], [0., 0.]], requires_grad=True)
        positives = torch.tensor([[True, False], [True, True]])
        negatives = torch.tensor([[False, True], [False, False]])
        loss = masked_per_positive_info_nce(logits, positives, negatives)
        self.assertEqual(loss.item(), 2000.)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.equal(logits.grad[1], torch.zeros(2)))
        with self.assertRaisesRegex(ValueError, "both positive and negative"):
            masked_per_positive_info_nce(logits, positives, positives)
        with self.assertRaisesRegex(ValueError, "No compound row"):
            masked_per_positive_info_nce(logits, torch.ones_like(positives), torch.zeros_like(negatives))


class FeatureCacheTest(unittest.TestCase):
    def test_reuse_rejects_another_split_corruption_or_misaligned_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'checkpoints').mkdir()
            np.savez(run / 'features.npz', rna=np.zeros((2, 256), dtype=np.float32),
                     compound=np.zeros((1, 256), dtype=np.float32), rna_ids=np.array([0, 1]), compound_ids=np.array([2]))
            metadata = dict(source_sha256='source', split_sha256={'train': 'train'},
                            base_checkpoint_sha256='backbone', backbone_cv_fold=1,
                            feature_runtime_fingerprint='runtime', feature_policy='fixed',
                            candidate_scope='all_rna', test_evaluated=False)
            previous = {**metadata, 'status': 'completed', 'runtime_verification_status': 'passed',
                        'feature_cache_sha256': sha256(run / 'features.npz')}
            (run / 'run_manifest.json').write_text(json.dumps(previous))
            torch.save(dict(base_checkpoint_sha256='backbone', projection_hidden_dim=256, projection_dim=128),
                       run / 'checkpoints/projection_epoch0.pt')
            rna, compound, hidden, dimension = load_feature_cache(run, metadata, [0, 1], [2])
            self.assertEqual((rna.shape, compound.shape, hidden, dimension), ((2, 256), (1, 256), 256, 128))
            with self.assertRaisesRegex(ValueError, 'incompatible split_sha256'):
                load_feature_cache(run, {**metadata, 'split_sha256': {'train': 'another'}}, [0, 1], [2])
            with self.assertRaisesRegex(ValueError, 'ID order'):
                load_feature_cache(run, metadata, [1, 0], [2])
            with (run / 'features.npz').open('ab') as handle:
                handle.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                load_feature_cache(run, metadata, [0, 1], [2])


if __name__ == '__main__':
    unittest.main()
