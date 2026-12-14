import unittest

import numpy as np
import pandas as pd
import torch

from retrieval.search_candidates import Condition, TrainingCandidates, batch_masks, rank_pools
from retrieval.train import masked_multi_positive_info_nce
from retrieval.losses import masked_per_positive_info_nce


class SearchCandidateTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([(7,0,'1'),(7,1,'1'),(7,2,'0'),(7,3,'0'),
                                   (9,3,'1'),(9,4,'0')],columns=['CompoundID','RNAID','Label'])
        self.data = TrainingCandidates(self.frame,7)

    def test_single_positive_never_turns_other_known_positives_negative(self):
        selected = self.data.select(7,Condition('one',scope='catalogue',positives='one'),
                                    np.random.default_rng(42))
        pos,neg,_ = selected
        self.assertEqual(len(pos),1)
        self.assertEqual(set(neg),{2,3,4,5,6})
        p,n = batch_masks([selected],np.arange(7),'cpu')
        omitted = next(iter({0,1}-set(pos)))
        self.assertFalse(p[0,omitted] or n[0,omitted])

    def test_label0_scope_never_invents_unlabelled_or_heldout_relationships(self):
        self.assertEqual(set(self.data.compound_ids),{7,9})
        with self.assertRaises(KeyError):
            self.data.pool(80,'label0')
        a = self.data.select(7,Condition('a'),np.random.default_rng(0))
        b = self.data.select(9,Condition('b'),np.random.default_rng(0))
        p,n = batch_masks([a,b],np.arange(7),'cpu')
        self.assertEqual(torch.nonzero(n[0]).flatten().tolist(),[2,3])
        self.assertFalse(n[0,4])  # Other query's negative remains unknown here.
        self.assertFalse(n[1,0])  # Other query's positive remains unknown here.

    def test_multi_positive_mass_matches_full_softmax_formula(self):
        selected = self.data.select(7,Condition('all',scope='catalogue'),np.random.default_rng(0))
        p,n = batch_masks([selected],np.arange(7),'cpu')
        logits = torch.tensor([[2.,1.,0.,-1.,.5,-.5,1.5]],requires_grad=True)
        actual = masked_multi_positive_info_nce(logits,p,n)
        expected = torch.logsumexp(logits,dim=1)-torch.logsumexp(logits[:,:2],dim=1)
        torch.testing.assert_close(actual,expected.mean())
        actual.backward()
        self.assertTrue((logits.grad[0,:2]<0).all())
        self.assertTrue((logits.grad[0,2:]>0).all())

    def test_per_positive_does_not_compete_positives_against_each_other(self):
        chosen = self.data.select(7,Condition('all'),np.random.default_rng(0))
        p,n = batch_masks([chosen],np.arange(7),'cpu')
        logits = torch.tensor([[2.,1.,0.,-1.,999.,999.,999.]],requires_grad=True)
        expected = torch.stack([torch.logsumexp(logits[0,[index,2,3]],dim=0)-logits[0,index]
                                for index in (0,1)]).mean()
        actual = masked_per_positive_info_nce(logits,p,n)
        torch.testing.assert_close(actual,expected)
        actual.backward()
        self.assertTrue((logits.grad[0,:2]<0).all())
        self.assertTrue((logits.grad[0,4:]==0).all())

    def test_mining_excludes_known_positives_and_refreshes(self):
        scores = np.array([[100.,99.,3.,2.,4.,1.,0.],[0.,1.,2.,100.,4.,5.,6.]])
        ranks = rank_pools(scores,self.data,'catalogue')
        self.assertEqual(ranks[7].tolist(),[4,2,3,5,6])
        c = Condition('hard',scope='catalogue',selection='hard_random',negative_count=4,hard_count=2)
        _,neg,hard = self.data.select(7,c,np.random.default_rng(2),ranks[7])
        self.assertEqual(hard.tolist(),[4,2])
        self.assertEqual(len(set(neg)),4)
        self.assertFalse({0,1}&set(neg))
        scores[0,6]=50.
        refreshed = rank_pools(scores,self.data,'catalogue')
        self.assertEqual(refreshed[7][0],6)

    def test_mining_rejects_ineligible_ranking(self):
        c = Condition('hard',selection='hard_random')
        with self.assertRaisesRegex(ValueError,'eligible'):
            self.data.select(7,c,np.random.default_rng(0),np.array([0,2,3]))

    def test_small_pools_are_capped_without_duplicates(self):
        c = Condition('hard',selection='hard_random')
        _,neg,hard = self.data.select(7,c,np.random.default_rng(0),np.array([3,2]))
        self.assertEqual(set(neg),{2,3})
        self.assertEqual(len(neg),2)
        self.assertEqual(len(hard),2)

    def test_conflicting_labels_are_rejected(self):
        bad = pd.concat([self.frame,pd.DataFrame([(7,0,'0')],columns=self.frame.columns)])
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            TrainingCandidates(bad,7)


if __name__=='__main__':
    unittest.main()
