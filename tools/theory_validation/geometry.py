"""Measurement library for the OD-CWA theory-validation experiments.

Implements the geometric quantities of the theoretical companion note
(Theoretical_Analysis/main.tex, v2):

    r        : known-class cluster radius in logit space (Assumption 7.1)
    Delta    : minimum inter-anchor distance (Assumption 7.2)
    m_y      : mean transport distance of unknown objects to anchor y
               (Assumption 7.3)
    sigma_U2 : proxy variance of unknown-class transport distances
               (Assumption 7.3)
    exponent : (Delta - 2 r)^2 / (2 sigma_U2), the exponent of the conditional
               open-set error bound (Proposition 7.2)

All functions are pure torch/numpy and require no detectron2 dependency, so
they can be unit-tested and reused by the standalone scripts.

Conventions
-----------
* logits   : (N, D) scores; the Faster R-CNN release has D=82, K=20.
* anchors  : (D, D) anchor matrix A_y (equidistant, not origin-centered).
* For single-point (Dirac) measures, the debiased Sinkhorn divergence equals
  the ground cost exactly. geomloss's p=1 convention is the Euclidean
  distance (p is the exponent of the Euclidean norm), so per-class "transport
  distances" are computed as Euclidean distances (see anchor_loss.py).
"""

import numpy as np
import torch


# ---------------------------------------------------------------------------
# distances
# ---------------------------------------------------------------------------

def class_anchor_distances(logits: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """(N, K+1) Euclidean distances between each logit vector and each anchor.

    For Dirac-to-Dirac transport this equals the exact debiased Sinkhorn value
    under geomloss's p=1 convention (Euclidean ground cost); see Theorem
    5.6(iv) and the audit section of the note.
    """
    logits = torch.as_tensor(logits, dtype=torch.float64)
    anchors = torch.as_tensor(anchors, dtype=torch.float64)
    return torch.cdist(logits, anchors, p=2)


def anchor_separation(anchors: torch.Tensor) -> float:
    """Delta = min_{y != y'} D(A_y, A_y') with D the Euclidean ground cost."""
    anchors = torch.as_tensor(anchors, dtype=torch.float64)
    if anchors.ndim != 2 or anchors.shape[0] < 2:
        raise ValueError("anchor_separation requires at least two 1-D anchors")
    d = torch.cdist(anchors, anchors, p=2)
    diagonal = torch.eye(anchors.shape[0], dtype=torch.bool, device=d.device)
    d = d.masked_fill(diagonal, float("inf"))
    return d.min().item()


# ---------------------------------------------------------------------------
# cluster geometry (known classes)
# ---------------------------------------------------------------------------

def cluster_radius(own_anchor_dist: torch.Tensor, quantile: float = 0.95) -> float:
    """r = quantile of d(L_i, A_{y_i}) over known-class proposals."""
    d = torch.as_tensor(own_anchor_dist, dtype=torch.float64)
    return torch.quantile(d, quantile).item()


def induced_gap(delta: float, r: float) -> float:
    """Delta - 2r: the foreign-anchor distance floor of Prop. 5.4."""
    return delta - 2.0 * r


# ---------------------------------------------------------------------------
# unknown-class tails
# ---------------------------------------------------------------------------

def unknown_tail_stats(dist_unknown: torch.Tensor):
    """Per-anchor means and descriptive pooled variance (not a tail certificate).

    dist_unknown: (N_U, K) tensor of distances from unknown-object logit
    vectors to the known-class anchors. The returned legacy sigma_U2 field is
    pooled sample variance after per-anchor centering. It is NOT necessarily a
    conservative sub-Gaussian proxy; see the v3 paper's conditional-bound section.
    """
    d = torch.as_tensor(dist_unknown, dtype=torch.float64)
    m = d.mean(dim=0)                                   # (K,) means m_y
    centered = d - m.unsqueeze(0)
    sigma_U2 = centered.pow(2).mean().item()
    return m.numpy(), sigma_U2


# ---------------------------------------------------------------------------
# conditional open-set error bound (Proposition 7.2)
# ---------------------------------------------------------------------------

def bound_exponent(delta: float, r: float, sigma_U2: float) -> float:
    """(Delta - 2r)^2 / (2 sigma_U^2); negative gaps are clamped to 0."""
    gap = max(delta - 2.0 * r, 0.0)
    if sigma_U2 <= 0:
        return float("inf") if gap > 0 else 0.0
    return gap ** 2 / (2.0 * sigma_U2)


def ose_bound(num_classes: int, delta: float, r: float, sigma_U2: float) -> float:
    """K * exp(-exponent), the conditional bound of Proposition 7.2."""
    return num_classes * float(np.exp(-bound_exponent(delta, r, sigma_U2)))


# ---------------------------------------------------------------------------
# decision-rule audit (Remark 7.3(ii))
# ---------------------------------------------------------------------------

def event_inclusion(min_anchor_dist_known_pred: torch.Tensor, r: float) -> float:
    """Fraction of supplied distances at or below r (legacy function name).

    This measures decision inclusion ONLY if the caller supplies distances to
    predicted anchors of actual known-classified detections. The geometry
    pipeline instead supplies all unknown-matched proposals' nearest distances,
    so its value is an idealized acceptance fraction, not deployed inclusion.
    """
    d = torch.as_tensor(min_anchor_dist_known_pred, dtype=torch.float64)
    if d.numel() == 0:
        return float("nan")
    return (d <= r).float().mean().item()


# ---------------------------------------------------------------------------
# cross-entropy lower bound (Theorem 5.2) and collapse statistics
# ---------------------------------------------------------------------------

def cross_entropy_lower_bound(z: torch.Tensor, W: torch.Tensor, labels: torch.Tensor,
                              num_classes: int):
    """Returns (loss, bound, gap) for Theorem 5.2 plus collapse diagnostics.

    z      : (N, h) embeddings (||z|| <= rho_Z is estimated, not assumed)
    W      : (K, h) classifier weight matrix (rows w_y)
    labels : (N,) integer labels in [0, K)
    """
    z = torch.as_tensor(z, dtype=torch.float64)
    W = torch.as_tensor(W, dtype=torch.float64)
    labels = torch.as_tensor(labels, dtype=torch.long)
    K = num_classes

    logits = z @ W.T                                    # (N, K)
    loss = torch.nn.functional.cross_entropy(logits, labels, reduction="mean").item()

    rho_Z = z.norm(dim=1).max().item()
    bound = float(np.log(1.0 + (K - 1) * np.exp(-np.sqrt(K) * rho_Z * W.norm().item() / (K - 1))))

    # collapse diagnostics (Remark 5.3 equality conditions)
    w_bar = W.mean(dim=0)
    within_var = torch.stack([
        z[labels == y].var(dim=0, unbiased=False).sum() if (labels == y).sum() > 1
        else torch.tensor(0.0, dtype=torch.float64)
        for y in range(K)
    ]).mean().item()
    gram = W @ W.T
    off_diag = gram[~torch.eye(K, dtype=torch.bool)]
    equiangular_cv = (off_diag.std() / (off_diag.abs().mean() + 1e-12)).item()
    weight_centering = w_bar.norm().item()
    centered_norms = (W - w_bar).norm(dim=1)
    norm_cv = (centered_norms.std() / (centered_norms.mean() + 1e-12)).item()

    diagnostics = {
        "rho_Z": rho_Z,
        "W_frobenius": W.norm().item(),
        "within_class_variance": within_var,
        "weight_centering_norm": weight_centering,
        "weight_offdiag_gram_cv": equiangular_cv,
        "centered_weight_norm_cv": norm_cv,
    }
    return loss, bound, loss - bound, diagnostics


# ---------------------------------------------------------------------------
# UPL focal weight (Proposition 6.1)
# ---------------------------------------------------------------------------

def focal_weight(p, alpha: float = 1.0):
    """w(p) = (1-p)^alpha * p; maximised at p* = 1/(alpha+1)."""
    p = torch.as_tensor(p, dtype=torch.float64)
    return (1.0 - p).pow(alpha) * p


def focal_peak(alpha: float = 1.0) -> float:
    return 1.0 / (alpha + 1.0)
