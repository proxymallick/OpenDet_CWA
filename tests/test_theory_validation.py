"""Unit tests validating the local mathematical claims of the OD-CWA
theoretical companion (Theoretical_Analysis/main.tex, v2).

Covered claims
--------------
A1  Lemma 4.1 / Prop 4.2 : per-anchor supervised-contrastive gradient equals
    the closed-form decomposition, and the attraction identity
    sum_p (P_ip - 1/|P|) z_p = q_i mu_i^P - mu_c holds exactly.
A2  Theorem 5.2          : cross-entropy lower bound holds on random
    configurations and is (near-)tight at the collapse configuration.
B3  Lemma 3.1            : cosine logit map respects the 2*alpha/rho_F
    Lipschitz bound; the bound also holds without spectral normalisation.
A3  Props 6.1-6.2        : focal weight w(p) peaks at 1/(alpha+1); UPL gradient
    signs under the stop-gradient convention (checked against the real UPLoss
    implementation by autograd).
D1  audit                : the original broadcast CWA distance is
    label-independent while the corrected class-specific distances are not.
C2  Theorem 5.6          : debiased Sinkhorn divergence of Dirac pairs equals
    the L1 cost exactly (basis of the corrected CWA option).

Run with:  python -m pytest tests/test_theory_validation.py -v
These tests need only torch, numpy and geomloss -- not detectron2.
"""

import importlib.util
import math
import os
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys_path_entry = REPO_ROOT
import sys
if sys_path_entry not in sys.path:
    sys.path.insert(0, sys_path_entry)

from tools.theory_validation import geometry as G  # noqa: E402
from tools.theory_validation.extract_features import (  # noqa: E402
    geometry_selection_mask,
    record_matches_geometry_source,
)
from tools.theory_validation.measure_geometry import resolve_anchors  # noqa: E402


def _load_module(name, rel_path):
    """Load a loss module by file path, bypassing opendet2/__init__ (which
    pulls in detectron2)."""
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(REPO_ROOT, rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_optimizer_resolves_none_bias_weight_decay(monkeypatch):
    """Detectron2 v0.5 uses None to mean the ordinary decay for biases.

    PyTorch 2.x's foreach SGD requires a numeric value in every parameter
    group, so the local optimizer builder must resolve that sentinel before
    constructing the optimizer.  Stub Detectron2 here to keep this regression
    test CPU-only and independent of a compiled Detectron2 installation.
    """
    detectron2 = ModuleType("detectron2")
    config = ModuleType("detectron2.config")
    config.CfgNode = object
    solver = ModuleType("detectron2.solver")
    solver_build = ModuleType("detectron2.solver.build")
    solver_build.maybe_add_gradient_clipping = lambda cfg, optimizer: optimizer
    detectron2.config = config
    detectron2.solver = solver
    solver.build = solver_build
    monkeypatch.setitem(sys.modules, "detectron2", detectron2)
    monkeypatch.setitem(sys.modules, "detectron2.config", config)
    monkeypatch.setitem(sys.modules, "detectron2.solver", solver)
    monkeypatch.setitem(sys.modules, "detectron2.solver.build", solver_build)

    optimizer_mod = _load_module(
        "odcwa_optimizer_regression", "opendet2/solver/build.py"
    )
    cfg = SimpleNamespace(SOLVER=SimpleNamespace(
        BASE_LR=0.01,
        WEIGHT_DECAY=1e-4,
        WEIGHT_DECAY_NORM=0.0,
        BIAS_LR_FACTOR=1.0,
        WEIGHT_DECAY_BIAS=None,
        OPTIMIZER="SGD",
        MOMENTUM=0.9,
    ))
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
    optimizer = optimizer_mod.build_optimizer(cfg, model)

    assert all(isinstance(group["weight_decay"], float)
               for group in optimizer.param_groups)
    assert any(group["weight_decay"] == cfg.SOLVER.WEIGHT_DECAY
               for group in optimizer.param_groups)


# ---------------------------------------------------------------------------
# A1: supervised contrastive gradient decomposition (Lemma 4.1, Prop 4.2)
# ---------------------------------------------------------------------------

def supcon_per_anchor(z_i, bank, bank_labels, label, tau):
    """Reference implementation of Eq. (6) of the note for one anchor."""
    pos = bank[bank_labels == label]
    neg = bank[bank_labels != label]
    comp = torch.cat([pos, neg])
    logits = (comp @ z_i) / tau
    logZ = torch.logsumexp(logits, dim=0)
    return -(pos @ z_i / tau - logZ).mean()


def supcon_gradient_closed_form(z_i, bank, bank_labels, label, tau):
    """Closed form of Eq. (7): attraction + repulsion decomposition."""
    pos = bank[bank_labels == label]
    neg = bank[bank_labels != label]
    comp = torch.cat([pos, neg])
    logits = (comp @ z_i) / tau
    P = torch.softmax(logits, dim=0)
    P_pos, P_neg = P[: len(pos)], P[len(pos):]
    attraction = ((P_pos - 1.0 / len(pos)).unsqueeze(1) * pos).sum(0)
    repulsion = (P_neg.unsqueeze(1) * neg).sum(0)
    return (attraction + repulsion) / tau


def test_supcon_gradient_matches_autograd():
    torch.manual_seed(0)
    h, n_bank, K = 16, 60, 4
    bank = torch.randn(n_bank, h, dtype=torch.float64)
    bank_labels = torch.randint(0, K, (n_bank,))
    z_i = torch.randn(h, dtype=torch.float64, requires_grad=True)
    label, tau = 1, 0.1

    loss = supcon_per_anchor(z_i, bank, bank_labels, label, tau)
    (g_auto,) = torch.autograd.grad(loss, z_i)
    g_closed = supcon_gradient_closed_form(z_i.detach(), bank, bank_labels, label, tau)
    assert torch.allclose(g_auto, g_closed, atol=1e-10), (g_auto - g_closed).abs().max()


def test_attraction_identity_exact():
    """Prop 4.2 corrected identity: sum_p (P_ip - 1/|P|) z_p = q_i mu_i^P - mu_c."""
    torch.manual_seed(1)
    h, n_pos = 8, 7
    z_i = torch.randn(h, dtype=torch.float64)
    pos = torch.randn(n_pos, h, dtype=torch.float64)
    neg = torch.randn(11, h, dtype=torch.float64)
    tau = 0.1
    comp = torch.cat([pos, neg])
    P = torch.softmax(comp @ z_i / tau, dim=0)
    P_pos = P[:n_pos]

    lhs = ((P_pos - 1.0 / n_pos).unsqueeze(1) * pos).sum(0)
    q_i = P_pos.sum()
    mu_P = (P_pos.unsqueeze(1) * pos).sum(0) / q_i
    mu_c = pos.mean(0)
    rhs = q_i * mu_P - mu_c
    assert torch.allclose(lhs, rhs, atol=1e-12)
    # and confirm the v1 (incorrect) form q_i (mu_P - mu_c) differs in general
    assert not torch.allclose(rhs, q_i * (mu_P - mu_c), atol=1e-6)


# ---------------------------------------------------------------------------
# A2: cross-entropy lower bound (Theorem 5.2)
# ---------------------------------------------------------------------------

def test_ce_bound_holds_on_random_configs():
    torch.manual_seed(2)
    K, h, per_class = 5, 8, 12
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(K * per_class, h, generator=g, dtype=torch.float64)
        z = z / z.norm(dim=1, keepdim=True) * (0.5 + torch.rand(K * per_class, 1, generator=g, dtype=torch.float64))
        W = torch.randn(K, h, generator=g, dtype=torch.float64)
        labels = torch.arange(K).repeat_interleave(per_class)
        loss, bound, gap, _ = G.cross_entropy_lower_bound(z, W, labels, K)
        assert loss >= bound - 1e-9, f"bound violated: loss={loss}, bound={bound}"


def test_ce_bound_tightens_at_collapse():
    """At the neural-collapse configuration the bound should approach equality."""
    K, h, per_class = 5, 8, 20
    # regular simplex in R^{K-1}, embedded in R^h
    X = torch.eye(K, dtype=torch.float64) - torch.ones(K, K, dtype=torch.float64) / K
    U, S, _ = torch.linalg.svd(X)
    xi = U[:, : K - 1] * S[: K - 1]
    xi = xi / xi.norm(dim=1, keepdim=True)          # rho_Z = 1 sphere
    z = xi.repeat_interleave(per_class, dim=0)
    W = xi.clone()                                   # w_y = xi_y, w_bar = 0
    labels = torch.arange(K).repeat_interleave(per_class)
    loss, bound, gap, diag = G.cross_entropy_lower_bound(z, W, labels, K)
    assert loss >= bound - 1e-9
    assert gap < 0.6, f"expected near-tight bound at collapse, gap={gap}"
    assert diag["within_class_variance"] < 1e-12
    assert diag["weight_centering_norm"] < 1e-9


# ---------------------------------------------------------------------------
# B3: cosine logit Lipschitz bound (Lemma 3.1), with and without SN
# ---------------------------------------------------------------------------

def cosine_logits(u, W, alpha=20.0):
    u_hat = u / u.norm(dim=1, keepdim=True)
    w_hat = W / W.norm(dim=1, keepdim=True)
    return alpha * (u_hat @ w_hat.T)


def test_cosine_lipschitz_bound_with_and_without_spectral_norm():
    torch.manual_seed(3)
    m, K1, alpha = 32, 21, 20.0
    feats = torch.randn(200, m, dtype=torch.float64) + 3.0   # keep norms away from 0
    rho_F = feats.norm(dim=1).min().item()

    for sn in (False, True):
        W = torch.randn(K1, m, dtype=torch.float64) * (5.0 if not sn else 1.0)
        if sn:
            sigma = torch.linalg.matrix_norm(W, 2)
            W = W / sigma
        L = cosine_logits(feats, W, alpha)          # (N, K+1)
        # Lemma 3.1 is a per-logit bound: |L_j(u) - L_j(v)| <= (2a/rho_F)||u-v||
        df = torch.cdist(feats, feats).clamp_min(1e-9)
        dl = (L.unsqueeze(0) - L.unsqueeze(1)).abs()      # (N, N, K+1)
        ratio = (dl / df.unsqueeze(-1)).max().item()
        assert ratio <= 2 * alpha / rho_F + 1e-6, (sn, ratio)


# ---------------------------------------------------------------------------
# A3: UPL focal weight and gradient signs (Props 6.1-6.2), real implementation
# ---------------------------------------------------------------------------

def test_focal_weight_peak():
    for alpha in (0.5, 1.0, 2.0, 4.0):
        p = torch.linspace(1e-6, 1 - 1e-6, 20001, dtype=torch.float64)
        w = G.focal_weight(p, alpha)
        p_star = p[w.argmax()].item()
        assert abs(p_star - G.focal_peak(alpha)) < 1e-3


def test_upl_gradient_signs_match_proposition_6_2():
    """Autograd check of sign claims against the real UPLoss (stop-gradient)."""
    up_mod = _load_module("uploss_mod", "opendet2/modeling/losses/unknown_probability_loss.py")
    torch.manual_seed(4)
    K = 20                       # known classes; scores have K+1 columns
    n_fg, n_bg = 4, 4
    loss_fn = up_mod.UPLoss(num_classes=K, sampling_metric="min_score", topk=3, alpha=1.0)

    scores = torch.randn(n_fg + n_bg, K + 1, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0, 3, 7, 11, K, K, K, K])             # K == background
    loss = loss_fn(scores, labels)
    loss.backward()
    grad = scores.grad

    # selected proposals: top-3 fg and top-3 bg by min_score metric
    fg_scores = scores[:n_fg].detach()
    pos_metric = -fg_scores.max(dim=1)[0]
    sel_fg = pos_metric.topk(3).indices

    for i in sel_fg:
        gt = labels[i].item()
        # implementation convention: the unknown target sits at column K-2 of
        # the GT-masked score row; map back to the original column index
        masked_col = K - 2
        unk_col = masked_col if masked_col < gt else masked_col + 1
        cols = [c for c in range(K + 1) if c != gt]
        assert grad[i, unk_col] < 0, "unknown-logit gradient must be negative"
        others = [c for c in cols if c != unk_col]
        assert (grad[i, others] >= -1e-12).all(), "non-GT known-logit gradients must be >= 0"
        assert abs(grad[i, gt]) < 1e-12, "GT logit is masked out of the UPL loss"


# ---------------------------------------------------------------------------
# D1 audit: broadcast vs class-specific CWA distances
# ---------------------------------------------------------------------------

def test_broadcast_cwa_is_label_independent_and_class_specific_is_not():
    anchor_mod = _load_module("anchor_mod", "opendet2/modeling/losses/anchor_loss.py")
    torch.manual_seed(5)
    K = 20
    n = 16
    logits = torch.randn(n, K + 1)

    mod = anchor_mod.AnchorwCrossEntropyLoss(num_classes=K, class_specific=False)
    mod.anchors = mod.anchors.cpu()
    _, dist_broadcast = mod.euclideanDistance(logits)
    # broadcast construction: every column identical -> gathered value ignores label
    cols_identical = (dist_broadcast - dist_broadcast[:, :1]).abs().max().item()
    assert cols_identical < 1e-5, "broadcast CWA should be (near) label-independent"

    mod_cs = anchor_mod.AnchorwCrossEntropyLoss(num_classes=K, class_specific=True)
    mod_cs.anchors = mod_cs.anchors.cpu()
    dist_cs = mod_cs.classSpecificDistances(logits)
    assert dist_cs.shape == (n, K)
    variation = dist_cs.std(dim=1).min().item()
    assert variation > 1e-3, "class-specific distances must vary across anchors"


def test_anchor_tensor_is_a_checkpointed_fixed_buffer():
    anchor_mod = _load_module("anchor_buffer_mod", "opendet2/modeling/losses/anchor_loss.py")
    mod = anchor_mod.AnchorwCrossEntropyLoss(num_classes=20, class_specific=True)
    assert "anchors" in dict(mod.named_buffers())
    assert "anchors" in mod.state_dict()
    assert "anchors" not in dict(mod.named_parameters())


def test_dirac_sinkhorn_equals_euclidean_cost():
    """Basis of the corrected CWA option: the Sinkhorn value of two Dirac
    measures equals the ground cost exactly. Note geomloss's p=1 convention is
    the *Euclidean* distance ||x - y||_2 (p is the exponent of the Euclidean
    norm), not the L1 norm as stated in the paper text."""
    geomloss = pytest.importorskip("geomloss")
    from geomloss import SamplesLoss
    torch.manual_seed(6)
    d = 21
    # (6, 1, d): batch of 6 single-point (Dirac) measures
    x = torch.randn(6, 1, d)
    y = torch.randn(6, 1, d)
    s = SamplesLoss("sinkhorn", p=1, blur=0.1, scaling=0.5, backend="tensorized")
    val = s(x, y)
    l2 = (x.squeeze(1) - y.squeeze(1)).norm(dim=1)
    # GeomLoss evaluates the epsilon-scaling schedule numerically.  Releases
    # 0.2.5 and 0.3.1 differ by a few 1e-4 in relative terms for this case,
    # even though the analytical single-Dirac value is exactly the ground
    # cost.  Use a strict relative error bound instead of a version-sensitive
    # absolute cutoff.
    relative_error = ((val - l2).abs() / l2.clamp_min(torch.finfo(l2.dtype).eps)).max()
    assert relative_error < 1e-3, relative_error


def test_anchor_separation_masks_only_the_diagonal():
    """Regression: multiplying an identity mask by inf creates off-diagonal NaNs."""
    anchors = torch.eye(4, dtype=torch.float64)
    delta = G.anchor_separation(anchors)
    assert math.isfinite(delta)
    assert delta == pytest.approx(math.sqrt(2.0))

    with pytest.raises(ValueError):
        G.anchor_separation(torch.ones(1, 4))


def test_geometry_uses_dumped_anchors_and_rejects_mismatch():
    trained = torch.randn(5, 5)
    resolved = resolve_anchors(None, {"anchors": trained}, {"anchors": trained.clone()}, 4)
    assert torch.equal(resolved, trained)

    with pytest.raises(ValueError, match="different anchors"):
        resolve_anchors(None, {"anchors": trained}, {"anchors": trained + 1}, 4)


def test_open_set_label_partition_excludes_knowns_from_unknown_tail():
    labels = torch.tensor([-1, 0, 19, 20, 79, 80])
    known = geometry_selection_mask(labels, "known", 20)
    unknown = geometry_selection_mask(labels, "unknown", 20)
    assert labels[known].tolist() == [0, 19]
    assert labels[unknown].tolist() == [20, 79, 80]

    with pytest.raises(ValueError, match="unsupported source"):
        geometry_selection_mask(labels, "other", 20)

    record = {"annotations": [{"category_id": 3}, {"category_id": 61}]}
    assert record_matches_geometry_source(record, "known", 20)
    assert record_matches_geometry_source(record, "unknown", 20)
    assert not record_matches_geometry_source({"annotations": []}, "unknown", 20)
