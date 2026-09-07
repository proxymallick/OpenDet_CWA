"""Small deterministic tests for the v3 post-training diagnostics (no datasets)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip('matplotlib')
pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.theory_validation import build_paper_results as P


def test_distances_and_offset_decomposition():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 82)); y = np.arange(30) % 20
    a = 10*np.eye(82)-5
    expected = np.linalg.norm(x-a[y],axis=1)
    np.testing.assert_allclose(P.distances(x,y),expected)
    centered = P.distances(x,y,True)
    np.testing.assert_allclose(expected**2,centered**2+82*(x.mean(axis=1)+5-10/82)**2)
    np.testing.assert_allclose(P.distances(x),np.linalg.norm(x[:,None,:]-a[None,:20,:],axis=2).min(axis=1))


def test_actual_logit_jensen_allows_imbalance_and_extra_outputs():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(100,82)); y=np.zeros(100,dtype=int);y[-1]=1
    small=P.ce_check(x,y,20);large=P.ce_check(x,y,82)
    assert small['slack'] >= 0 and large['slack'] >= 0
    assert large['ce'] >= small['ce']


def test_auc_direction_and_ties():
    assert P.auc(np.array([0,1]),np.array([2,3])) == 1
    assert P.auc(np.ones(3),np.ones(7)) == .5
    assert P.auc(np.array([2,3]),np.array([0,1])) == 0


def test_effective_spectral_head_and_feasibility_floor():
    prefix='roi_heads.box_predictor.cls_score.'
    w=torch.diag(torch.tensor([1.,2.],dtype=torch.float64))
    c={'model':{prefix+'weight_orig':w,prefix+'weight_u':torch.tensor([0.,1.]),prefix+'weight_v':torch.tensor([0.,1.])}}
    b,s,sigma=P.effective_head(c)
    assert s == 1 and sigma == 2
    assert 5*np.sqrt(82)-20*s > 5*np.sqrt(2)
    torch.testing.assert_close(b,w/2)


def test_image_bootstrap_is_reproducible():
    v=np.array([1.,2.,3.,4.,5.]);lengths=np.array([2,3])
    first=P.bootstrap_quantile(v,lengths,.95,20,np.random.default_rng(7))
    second=P.bootstrap_quantile(v,lengths,.95,20,np.random.default_rng(7))
    np.testing.assert_array_equal(first,second)
    assert 1 <= first[0] <= first[1] <= 5
    interval=P.bootstrap_rate(np.ones(5,dtype=bool),lengths,20,np.random.default_rng(7))
    np.testing.assert_allclose(interval,[1,1])
