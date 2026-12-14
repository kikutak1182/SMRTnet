"""Candidate selection for controlled retrieval experiments.

Only the caller's training frame supplies labels. The optional catalogue scope
explicitly treats unlabelled pairs as weak negatives without rewriting labels.
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Condition:
    name: str
    scope: str = 'label0'
    positives: str = 'all'
    loss: str = 'per_positive'
    selection: str = 'all'
    negative_count: int = 160
    hard_count: int = 32


CONDITIONS = (
    Condition('label0_random2_p1', positives='one', loss='positive_mass', selection='random', negative_count=2),
    Condition('label0_all_p1', positives='one', loss='positive_mass'),
    Condition('catalogue_all_p1', scope='catalogue', positives='one', loss='positive_mass'),
    Condition('label0_all_mass', loss='positive_mass'),
    Condition('catalogue_all_mass', scope='catalogue', loss='positive_mass'),
    Condition('label0_all_per_positive'),
    Condition('catalogue_all_per_positive', scope='catalogue'),
    Condition('label0_random160', selection='random'),
    Condition('label0_hard32_random128', selection='hard_random'),
    Condition('catalogue_random160', scope='catalogue', selection='random'),
    Condition('catalogue_hard32_random128', scope='catalogue', selection='hard_random'),
)


class TrainingCandidates:
    def __init__(self, frame, num_rnas):
        self.num_rnas = num_rnas
        self.positive = {}
        self.label0 = {}
        for compound, group in frame.groupby('CompoundID', sort=True):
            cid = int(compound)
            self.positive[cid] = np.sort(group.loc[group.Label=='1', 'RNAID'].unique()).astype(np.int64)
            self.label0[cid] = np.sort(group.loc[group.Label=='0', 'RNAID'].unique()).astype(np.int64)
            if not len(self.positive[cid]) or not len(self.label0[cid]):
                raise ValueError('Each training compound must have positives and label0 examples')
            if np.intersect1d(self.positive[cid], self.label0[cid]).size:
                raise ValueError('Conflicting labels in training inputs')
            ids = np.concatenate((self.positive[cid], self.label0[cid]))
            if ids.min()<0 or ids.max()>=num_rnas:
                raise ValueError('RNA IDs fall outside the catalogue')
        self.compound_ids = np.array(sorted(self.positive), dtype=np.int64)
        self.catalogue_negative = {cid:np.setdiff1d(np.arange(num_rnas), pos)
                                   for cid,pos in self.positive.items()}

    def pool(self, cid, scope):
        if scope=='label0':
            return self.label0[cid]
        if scope=='catalogue':
            return self.catalogue_negative[cid]
        raise ValueError(f'Unknown negative scope: {scope}')

    def select(self, cid, condition, rng, ranked=None):
        known_positive = self.positive[cid]
        if condition.positives=='one':
            positive = rng.choice(known_positive, size=1, replace=False)
        elif condition.positives=='all':
            positive = known_positive.copy()
        else:
            raise ValueError('Unknown positive selection')
        pool = self.pool(cid, condition.scope)
        hard = np.empty(0, dtype=np.int64)
        if condition.selection=='all':
            negative = pool.copy()
        elif condition.selection=='random':
            negative = rng.choice(pool, size=min(len(pool),condition.negative_count), replace=False)
        elif condition.selection=='hard_random':
            if ranked is None or not np.array_equal(np.sort(ranked), pool):
                raise ValueError('Hard ranking must contain exactly the eligible training negative pool')
            hard = ranked[:min(condition.hard_count,len(pool),condition.negative_count)]
            rest = np.setdiff1d(pool, hard)
            count = min(condition.negative_count-len(hard),len(rest))
            negative = np.concatenate((hard,rng.choice(rest,size=count,replace=False)))
        else:
            raise ValueError('Unknown negative selection')
        if np.intersect1d(known_positive,negative).size:
            raise ValueError('Known positives must never become negatives, even in single-positive conditions')
        return positive.astype(np.int64),negative.astype(np.int64),hard.astype(np.int64)


def batch_masks(selections, rna_ids, device):
    """Other queries' candidates do not silently become in-batch negatives."""
    positions = {int(rid):index for index,rid in enumerate(rna_ids)}
    positive = torch.zeros((len(selections),len(rna_ids)),dtype=torch.bool,device=device)
    negative = torch.zeros_like(positive)
    for index,(pos,neg,_) in enumerate(selections):
        positive[index,[positions[int(rid)] for rid in pos]]=True
        negative[index,[positions[int(rid)] for rid in neg]]=True
    if bool((positive&negative).any()):
        raise ValueError('Selected positive and negative masks overlap')
    return positive,negative


def rank_pools(scores, candidates, scope):
    """Stable ranking over eligible IDs; scores must align with sorted train IDs."""
    if scores.shape!=(len(candidates.compound_ids),candidates.num_rnas) or not np.isfinite(scores).all():
        raise ValueError('Invalid train-only mining score matrix')
    ranks = {}
    for index,cid in enumerate(candidates.compound_ids):
        pool = candidates.pool(int(cid),scope)
        ranks[int(cid)] = pool[np.argsort(-scores[index,pool],kind='stable')]
    return ranks
