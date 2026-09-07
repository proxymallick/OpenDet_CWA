#!/usr/bin/env python
"""Measure the logit-space geometry of a trained OD-CWA checkpoint.

Consumes the dumps produced by extract_features.py (a --known dump and an
--unknown dump) and computes every quantity appearing in the conditional
open-set error bound of the theoretical companion note (Proposition 7.2):

    r        known-class cluster radius (quantile of d(L_i, A_{y_i}))
    Delta    minimum inter-anchor distance
    m_y      mean unknown-to-anchor distances
    sigma_U2 proxy variance of unknown transport distances
    exponent (Delta - 2r)^2 / (2 sigma_U^2)
    bound    K * exp(-exponent)
    event-inclusion rate of the idealised anchor-distance decision rule

Also reports the Theorem 5.2 cross-entropy bound check and collapse
diagnostics when classifier weights are available.

Example:
    python tools/theory_validation/measure_geometry.py \
        --known geometry_known.pt --unknown geometry_unknown.pt \
        --out geometry_run1.json
"""

import argparse
import json
import os
import sys
import warnings

import torch

sys.path.insert(0, os.getcwd())
from tools.theory_validation import geometry as G  # noqa: E402


def load_dump(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    if not d.get("records"):
        raise ValueError(
            f"feature dump contains no retained proposals: {path}; "
            "check the source label partition and dataset range"
        )
    logits = torch.cat([r["logits"] for r in d["records"]])
    gt = torch.cat([r["gt_label"] for r in d["records"]])
    emb = None
    if d["records"] and d["records"][0].get("embeddings") is not None:
        emb = torch.cat([r["embeddings"] for r in d["records"]])
    return logits, gt, emb, d


def simplex_anchors(num_classes: int, val: float = 5.0) -> torch.Tensor:
    """The anchor initialisation used in anchor_loss.set_anchors."""
    anch = torch.diag(torch.ones(num_classes + 1) * val)
    return torch.where(anch != 0, anch, torch.tensor(-val))


def resolve_anchors(anchor_path, known_dump, unknown_dump, num_classes):
    """Use an explicit matrix, then dump metadata, then a warned fallback."""
    if anchor_path:
        anchors = torch.load(anchor_path, map_location="cpu", weights_only=False)
        if isinstance(anchors, dict) and "anchors" in anchors:
            anchors = anchors["anchors"]
        return torch.as_tensor(anchors)

    known_anchors = known_dump.get("anchors")
    unknown_anchors = unknown_dump.get("anchors")
    if known_anchors is not None:
        known_anchors = torch.as_tensor(known_anchors)
        if unknown_anchors is not None and not torch.allclose(
                known_anchors, torch.as_tensor(unknown_anchors)):
            raise ValueError("known and unknown dumps were produced with different anchors")
        return known_anchors

    warnings.warn(
        "feature dump has no anchor metadata; using simplex initialization. "
        "Re-run extract_features.py for checkpoint-faithful geometry.",
        stacklevel=2,
    )
    return simplex_anchors(num_classes)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--known", required=True, help="extract_features dump, source=known")
    p.add_argument("--unknown", required=True, help="extract_features dump, source=unknown")
    p.add_argument("--num-classes", type=int, default=20)
    p.add_argument("--radius-quantile", type=float, default=0.95)
    p.add_argument("--anchors", default=None,
                   help="optional .pt/.pth file with the anchor matrix; "
                        "defaults to the simplex initialisation")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    k_logits, k_gt, k_emb, k_meta = load_dump(args.known)
    u_logits, u_gt, u_emb, u_meta = load_dump(args.unknown)

    if k_meta.get("source") != "known" or u_meta.get("source") != "unknown":
        raise ValueError("--known and --unknown dumps have incorrect source metadata")
    k_mode = k_meta.get("anchor_class_specific")
    u_mode = u_meta.get("anchor_class_specific")
    if k_mode is not None and u_mode is not None and k_mode != u_mode:
        raise ValueError("known and unknown dumps use different CWA modes")

    anchors = resolve_anchors(
        args.anchors, k_meta, u_meta, args.num_classes
    )
    expected_width = k_logits.shape[1]
    if anchors.ndim != 2 or anchors.shape[1] != expected_width:
        raise ValueError(
            f"anchor matrix shape {tuple(anchors.shape)} is incompatible with "
            f"logit width {expected_width}"
        )
    if anchors.shape[0] < args.num_classes:
        raise ValueError(
            f"need at least {args.num_classes} anchors, found {anchors.shape[0]}"
        )

    # ---- known-class geometry ------------------------------------------------
    kdist = G.class_anchor_distances(k_logits, anchors)          # (N, K+1)
    labelled = (k_gt >= 0) & (k_gt < args.num_classes)
    if not labelled.any():
        raise ValueError("known dump has no GT-matched proposals; check dataset and IoU matching")
    own = kdist[labelled, :][torch.arange(labelled.sum()), k_gt[labelled]]
    r = G.cluster_radius(own, args.radius_quantile)
    delta = G.anchor_separation(anchors[: args.num_classes])

    # ---- unknown-class tails --------------------------------------------------
    # Open-set VOC/COCO registrations may contain both VOC known objects
    # (0..K-1) and held-out COCO objects (K and above). Only the latter belong
    # in the unknown-tail distribution.
    unknown_labelled = u_gt >= args.num_classes
    if not unknown_labelled.any():
        raise ValueError(
            "unknown dump has no GT-matched proposals; unknown-tail statistics "
            "must be computed on annotated unknown objects, not background proposals"
        )
    u_object_logits = u_logits[unknown_labelled]
    udist = G.class_anchor_distances(
        u_object_logits, anchors[: args.num_classes]
    )
    m_y, sigma_U2 = G.unknown_tail_stats(udist)

    # ---- conditional bound -----------------------------------------------------
    exponent = G.bound_exponent(delta, r, sigma_U2)
    bound = G.ose_bound(args.num_classes, delta, r, sigma_U2)

    # ---- decision-rule audit ---------------------------------------------------
    # predicted known class of unknown objects: min-distance anchor vs. rule
    pred_anchor_dist = udist.min(dim=1).values
    inclusion_at_r = G.event_inclusion(pred_anchor_dist, r)

    # ---- CE bound check on known data (Theorem 5.2) ----------------------------
    # embeddings z and classifier weights W are only both available if dumped;
    # here we use logits-space identity as a fallback diagnostic and skip when
    # embeddings are absent.
    ce = None
    if k_emb is not None:
        labelled_idx = labelled.nonzero().squeeze(1)
        z = k_emb[labelled_idx]
        y = k_gt[labelled_idx]
        # proxy W: class means of z (diagnostic only; see note Section 5.1)
        present_classes = [
            c for c in range(args.num_classes) if (y == c).any()
        ]
        W = torch.stack([z[y == c].mean(0) for c in present_classes])
        z_chunks = [z[y == c] for c in present_classes]
        z2 = torch.cat(z_chunks)
        # Remap possibly sparse original class IDs to the rows of proxy W.
        y2 = torch.cat([
            torch.full((len(chunk),), new_c, dtype=torch.long)
            for new_c, chunk in enumerate(z_chunks)
        ])
        loss, bnd, gap, diag = G.cross_entropy_lower_bound(z2, W, y2, W.shape[0])
        ce = {"ce_loss": loss, "lower_bound": bnd, "gap": gap,
              "bound_holds": bool(loss >= bnd), "diagnostics": diag}

    result = {
        "interpretation": "Descriptive diagnostics only; legacy bound fields are not certified probabilities. Use build_paper_results.py for the v3 paper.",
        "certified_bound": False,
        "subgaussian_proxy_verified": False,
        "deployed_decision_inclusion_verified": False,
        "pooled_variance_is_descriptive_only": True,
        "known_dump": args.known,
        "unknown_dump": args.unknown,
        "n_known_proposals": int(k_logits.shape[0]),
        "n_unknown_proposals": int(u_logits.shape[0]),
        "n_labelled_known": int(labelled.sum()),
        "n_labelled_unknown": int(unknown_labelled.sum()),
        "anchor_class_specific": k_mode,
        "cluster_radius_r": r,
        "radius_quantile": args.radius_quantile,
        "anchor_separation_delta": delta,
        "induced_gap_delta_minus_2r": G.induced_gap(delta, r),
        "separation_condition_holds": bool(delta > 2 * r),
        "unknown_mean_distances_m_y": m_y.tolist(),
        "unknown_min_mean_distance": float(m_y.min()),
        "unknown_mean_condition_holds": bool(m_y.min() >= delta - r),
        "sigma_U2": sigma_U2,
        "bound_exponent": exponent,
        "ose_bound_K_exp": bound,
        "event_inclusion_unknown_at_r": inclusion_at_r,
        "unknown_anchor_acceptance_at_r": inclusion_at_r,
        "ce_bound_check": ce,
    }

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
