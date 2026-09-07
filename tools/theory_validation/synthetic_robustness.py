#!/usr/bin/env python
"""Synthetic contamination experiment validating Proposition 5.5 / Cor. 5.6.

Claim under test: the influence of a single outlier on the fitted centre is
  * unbounded and linear in the outlier displacement for the squared-L2 centre
    loss (the mean), and
  * bounded for the 1-Wasserstein / geometric-median objective with a metric
    ground cost (bounded influence function).

Protocol: draw N clean points ~ N(0, I_d). Contaminate with an epsilon-fraction
of outliers displaced by delta along a fixed direction. Fit
    mu_L2 = argmin sum ||x_i - mu||^2          (closed form: the mean)
    mu_W  = argmin sum ||x_i - mu||_1          (Weiszfeld/geometric median,
                                                 the W_1-to-Dirac objective)
and report ||mu_eps - mu_0|| versus delta. Prediction: L2 drift grows linearly
with delta; the geometric-median drift stays bounded.

Outputs a JSON table; plot delta vs drift for the paper if desired.
"""

import argparse
import json

import torch


def geometric_median(x: torch.Tensor, iters: int = 500, eps: float = 1e-8) -> torch.Tensor:
    """Weiszfeld iterations for min_mu sum_i ||x_i - mu||_1."""
    mu = x.mean(dim=0)
    for _ in range(iters):
        d = (x - mu).norm(dim=1).clamp_min(eps)
        w = 1.0 / d
        mu = (x * w.unsqueeze(1)).sum(dim=0) / w.sum()
    return mu


def run(n_clean=2000, eps=0.05, deltas=(0, 1, 2, 5, 10, 20, 50, 100), dim=21, seed=0):
    g = torch.Generator().manual_seed(seed)
    clean = torch.randn(n_clean, dim, generator=g)
    n_out = max(1, int(eps * n_clean))
    rows = []
    for delta in deltas:
        direction = torch.zeros(dim)
        direction[0] = 1.0
        outliers = clean.mean(0) + delta * direction + 0.1 * torch.randn(n_out, dim, generator=g)
        data = torch.cat([clean, outliers])
        mu_l2 = data.mean(0)
        mu_w = geometric_median(data)
        drift_l2 = (mu_l2 - clean.mean(0)).norm().item()
        drift_w = (mu_w - geometric_median(clean)).norm().item()
        rows.append({"delta": delta, "drift_L2_mean": drift_l2,
                     "drift_W1_median": drift_w})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--n-clean", type=int, default=2000)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    rows = run(n_clean=args.n_clean, eps=args.eps)
    print(f"{'delta':>8} {'drift L2 (mean)':>16} {'drift W1 (median)':>18}")
    for r in rows:
        print(f"{r['delta']:>8} {r['drift_L2_mean']:>16.4f} {r['drift_W1_median']:>18.4f}")

    verdict = rows[-1]["drift_W1_median"] < 0.5 * rows[-1]["drift_L2_mean"]
    print("\nPrediction (bounded W1 influence, linear L2 influence):",
          "SUPPORTED" if verdict else "NOT SUPPORTED")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"eps": args.eps, "n_clean": args.n_clean, "rows": rows,
                       "prediction_supported": verdict}, f, indent=2)


if __name__ == "__main__":
    main()
