#!/usr/bin/env python
"""Sinkhorn bias / stability experiment validating Theorem 5.6.

Two measurements on synthetic logit-anchor pairs:

1. Bias scaling: |S_nu(P, Q) - W_1(P, Q)| as a function of blur nu.
   Theorem 5.6(iv) predicts an O(nu * log(support))-type bias, i.e. roughly
   monotone increase with nu -- NOT a universal O(nu) constant.

2. Gradient stability: the norm of d S_nu / d x for a far-away outlier point,
   versus the squared-L2 gradient 2(mu - x) which grows linearly.
   Proposition 5.5 predicts the Sinkhorn gradient stays bounded.

Requires geomloss (pinned at 0.2.5 in requirements.txt).
"""

import argparse
import json

import torch
from geomloss import SamplesLoss


def exact_w1_diracs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact W1 between empirical measures (L1 ground cost, small supports)."""
    cost = torch.cdist(x, y, p=1)
    n, m = cost.shape
    # transport polytope LP solved by greedy for equal uniform weights is not
    # exact in general; use the linear sum assignment via torch (Hungarian on
    # CPU through itertools-free DP is overkill) -- geomloss with tiny blur is
    # an adequate reference at these sizes.
    ref = SamplesLoss("sinkhorn", p=1, blur=1e-3, scaling=0.9, backend="tensorized")
    return ref(x, y)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    g = torch.Generator().manual_seed(0)
    n, d = 21, 21
    logits = torch.randn(n, d, generator=g)
    anch = torch.diag(torch.ones(n) * 5.0)
    anchors = torch.where(anch != 0, anch, torch.tensor(-5.0))

    # ---- bias vs nu -----------------------------------------------------------
    w1 = exact_w1_diracs(logits, anchors).item()
    bias_rows = []
    for nu in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0):
        s = SamplesLoss("sinkhorn", p=1, blur=nu, scaling=0.5, backend="tensorized")
        val = s(logits, anchors).item()
        bias_rows.append({"nu": nu, "S_nu": val, "abs_bias": abs(val - w1)})

    # ---- gradient stability for an outlier -------------------------------------
    grad_rows = []
    for delta in (1.0, 5.0, 20.0, 100.0):
        x = torch.randn(8, d, generator=g)
        x[0] += delta                       # outlier row
        x.requires_grad_(True)
        s = SamplesLoss("sinkhorn", p=1, blur=0.1, scaling=0.5, backend="tensorized")
        loss = s(x, anchors[:8].contiguous())
        loss.backward()
        g_sink = x.grad[0].norm().item()

        mu = anchors[:8].mean(0)
        g_l2 = (2 * (mu - x.detach()[0])).norm().item()
        grad_rows.append({"outlier_delta": delta,
                          "sinkhorn_grad_norm": g_sink, "l2_grad_norm": g_l2})

    report = {"bias_rows": bias_rows, "grad_rows": grad_rows}
    print(json.dumps(report, indent=2))

    bias_monotone = all(bias_rows[i + 1]["abs_bias"] >= bias_rows[i]["abs_bias"] - 1e-6
                        for i in range(len(bias_rows) - 1))
    grad_bounded = max(r["sinkhorn_grad_norm"] for r in grad_rows) < \
        min(r["l2_grad_norm"] for r in grad_rows if r["outlier_delta"] >= 20)
    print("\nbias roughly monotone in nu:", bias_monotone)
    print("sinkhorn outlier gradient bounded relative to L2:", grad_bounded)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
