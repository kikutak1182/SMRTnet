"""Synthetic checks of test stratification, aggregation and secondary deployment."""
import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('rdkit')
pytest.importorskip('sklearn')
pytest.importorskip('faiss')

from retrieval.dual_pack import blend
from retrieval.dual_report import METRICS, strata, summarize


def test_support_uses_train_positives_only():
    s = 'A'*30+'U'
    data = dict(rnas=[(s,'.'*31),(s,'('*31),('G'+s[:-1],'.'*31),('G'*31,'.'*31)],
                positive={0:{0},1:{1,2,3}})
    masks = strata(data,[0])
    for i, key in enumerate(('same_input','same_sequence_other_structure',
                             'other_sequence_shared_30nt','rest')):
        np.testing.assert_array_equal(np.flatnonzero(masks[key]),[i])


def test_summary_weights_each_fold_once():
    rows = [dict(fold=i,method='toy',dim=i,queries=3*i,**{m:i/10 for m in METRICS})
            for i in range(1,6)]
    stats, = summarize(rows)
    assert stats['compound_recall100']==pytest.approx(.3)
    assert stats['compound_recall100_sd']==pytest.approx(np.sqrt(.025))
    with pytest.raises(ValueError):
        summarize(rows[:-1]+rows[:1])


def test_deployed_fusion_replays_archived_towers():
    pytest.importorskip('torch_geometric')
    from retrieval.dual_search import factors, combine
    rng = np.random.default_rng(42)
    main,aux = [(rng.normal(size=(4,d)).astype('f'),rng.normal(size=(12,d)).astype('f'))
                for d in (4,7)]
    train = [0,2]
    seen = np.arange(12)%3==1
    for alpha in (.15,.3,.5):
        params = factors(main,aux,alpha,train,seen)
        c,r = blend([main,aux],train,seen,alpha)
        np.testing.assert_allclose(combine(main[0],aux[0],params,'chem'),c,atol=1e-6)
        np.testing.assert_allclose(combine(main[1],aux[1],params,'rna'),r,atol=1e-6)
        with pytest.raises(ValueError):
            combine(main[1],aux[1],params,'unknown')
