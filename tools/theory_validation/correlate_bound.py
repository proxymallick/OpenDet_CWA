#!/usr/bin/env python
"""Correlate the theoretical bound exponent with measured open-set metrics.

This is the central falsifiable test of the companion note (Section 7):
across configurations (OD, OD-SN, OD-CWA, ablations), does the bound exponent

    (Delta - 2r)^2 / (2 sigma_U^2)

rank-correlate with AOSE (negative correlation expected) and WI? A Spearman
test is used because only monotone relationships are predicted.

Inputs: a directory of geometry JSONs from measure_geometry.py (one per
configuration) and a metrics JSON mapping configuration name -> measured
metrics, e.g.

    {
      "od":          {"AOSE": 9432, "WI": 12.96, "mAP_K": 57.86, "AP_U": 14.78},
      "od_cwa":      {"AOSE": 8748, "WI": 11.70, "mAP_K": 57.86, "AP_U": 15.36}
    }

The geometry JSON files must be named <config>.json and live in --geometry-dir.

Example:
    python tools/theory_validation/correlate_bound.py \
        --geometry-dir geometry_jsons/ --metrics metrics.json
"""

import argparse
import glob
import json
import math
import os
import sys


def spearman(x, y):
    """Spearman rank correlation, no scipy dependency."""
    def rank(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            mean_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = mean_rank
            i = j + 1
        return ranks

    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (vx * vy) if vx > 0 and vy > 0 else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--geometry-dir", required=True)
    p.add_argument("--metrics", required=True, help="metrics JSON (see docstring)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    with open(args.metrics) as f:
        metrics = json.load(f)

    rows = []
    for path in sorted(glob.glob(os.path.join(args.geometry_dir, "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name not in metrics:
            continue
        with open(path) as f:
            g = json.load(f)
        row = {
            "config": name,
            "exponent": g["bound_exponent"],
            "induced_gap": g["induced_gap_delta_minus_2r"],
            "cluster_radius_r": g["cluster_radius_r"],
            "sigma_U2": g["sigma_U2"],
        }
        row.update(metrics[name])
        rows.append(row)

    if len(rows) < 3:
        print(f"need >= 3 matched configurations, found {len(rows)}")
        sys.exit(1)

    exponent = [r["exponent"] for r in rows]
    report = {"n_configs": len(rows), "rows": rows, "spearman": {}}
    for metric in ("AOSE", "WI", "AP_U", "mAP_K"):
        if all(metric in r for r in rows):
            vals = [r[metric] for r in rows]
            report["spearman"][metric] = spearman(exponent, vals)

    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)

    # expectation: exponent up => AOSE down (rho < 0), WI down (rho < 0),
    # AP_U up (rho > 0). mAP_K has no predicted sign.
    print("\nExpected signs: AOSE<0, WI<0, AP_U>0 (mAP_K: no prediction)")


if __name__ == "__main__":
    main()
