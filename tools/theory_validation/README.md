# Theory Validation Toolkit

## Current paper: v3.0 (completed run and corrected interpretation)

`Theoretical_Analysis/main.tex` / `main.pdf` now report the completed seed-42
class-specific Faster R-CNN run. Reproduce its tables, figures, actual-head
spectral audit, radius/centering sensitivity, actual-logit CE checks, and
image-cluster bootstrap intervals locally, without CUDA:

```bash
python tools/theory_validation/build_paper_results.py \
  --results vastai-results --out Theoretical_Analysis/results --bootstrap 500
python -m pytest tests/test_paper_results.py -q
cd Theoretical_Analysis
tectonic --keep-logs main.tex
```

Dependencies: PyTorch, NumPy, SciPy, Matplotlib; pytest for tests. Inputs are
trusted locally generated PyTorch pickle artifacts. Do not load untrusted
checkpoints. `results/paper_results.json` includes SHA-256 provenance. The
bootstrap is over retained images, not independent proposals or training seeds.

For the historical implementation/numerical audit, use a separate CPU
environment with PyTorch 2.0.1 and GeomLoss 0.2.5, then run:

```bash
python tools/theory_validation/check_implementation_math.py \
  | tee Theoretical_Analysis/results/implementation_checks.jsonl
```

Important corrections to the older toolkit description below:

- The executed Faster R-CNN head is spectrally normalized, not row-cosine:
  its pre-hook replaces the row-normalized temporary weight. The older abstract
  cosine test does not verify the actual head.
- Raw anchor separation is structurally infeasible at the saved head scales.
  A negative gap must not be squared and advertised as a useful certificate.
- Pooled variance is descriptive, not a conservative sub-Gaussian proxy;
  `measure_geometry.py` now explicitly marks its legacy bound fields uncertified.
- Its legacy `event_inclusion_unknown_at_r` field is unknown-proposal anchor
  acceptance, not inclusion of deployed softmax/NMS predictions.
- The old contrastive-mean CE diagnostic uses a surrogate classifier and
  unbalanced samples; the v3 script checks actual logits with a frequency-valid
  Jensen bound instead.
- GeomLoss 0.2.5 has a floored Euclidean cost. Ideal singleton mathematics is
  not exact finite-library equality. The current point path uses `torch.cdist`.
- Only Faster R-CNN has a completed run. RetinaNet configs are **not ready to
  run**: the audit reproduces output-width and contrastive-loss signature errors.
- One completed seed and no matched baseline do not establish improvement.

The sections below retain the earlier toolkit workflow and historical theorem
numbering for compatibility; interpret their claims subject to these corrections.

For the tested four-RTX-3060 Vast.ai setup, environment bootstrap, smoke-test,
training, transfer, and checkpoint-analysis commands are documented in
`tools/vastai/README.md`.

Experiments validating the theoretical companion note
(`Theoretical_Analysis/main.tex`, v2) for the OD-CWA paper
(arXiv:2401.05594). Each script names the claim it tests and its
falsification criterion.

## Unit tests (no detectron2 / GPU / dataset needed)

```bash
python -m pytest tests/test_theory_validation.py -v
```

| Test | Claim checked |
|---|---|
| `test_supcon_gradient_matches_autograd` | Lemma 4.1: per-anchor CFL gradient = closed-form decomposition |
| `test_attraction_identity_exact` | Prop 4.2: attraction term = `q_i mu_i^P - mu_c` exactly |
| `test_ce_bound_holds_on_random_configs` | Thm 5.2: CE lower bound never violated (balanced labels) |
| `test_ce_bound_tightens_at_collapse` | Thm 5.2 + Remark 5.3: bound is near-tight at the simplex/collapse configuration |
| `test_cosine_lipschitz_bound_with_and_without_spectral_norm` | Lemma 3.1: per-logit `2*alpha/rho_F` bound; holds with and without SN (Remark 3.2) |
| `test_focal_weight_peak` | Prop 6.1: `w(p)` peaks at `p* = 1/(alpha+1)` |
| `test_upl_gradient_signs_match_proposition_6_2` | Prop 6.2: UPL gradient signs under stop-gradient, against the real `UPLoss` |
| `test_broadcast_cwa_is_label_independent_and_class_specific_is_not` | Audit (Sec. 8): original CWA value is label-independent; corrected option is not |
| `test_dirac_sinkhorn_equals_euclidean_cost` | Thm 5.6 basis: Dirac-pair Sinkhorn = ground cost exactly |
| `test_anchor_separation_masks_only_the_diagonal` | Regression: finite minimum inter-anchor separation (no `0 * inf` NaNs) |
| `test_geometry_uses_dumped_anchors_and_rejects_mismatch` | Checkpoint integrity: use stored anchors and reject mixed-checkpoint dumps |
| `test_optimizer_resolves_none_bias_weight_decay` | Regression: resolve Detectron2 v0.5's `None` bias-decay sentinel before PyTorch 2.x foreach SGD |

## Synthetic experiments (CPU, minutes)

```bash
python tools/theory_validation/synthetic_robustness.py --out robustness.json
python tools/theory_validation/sinkhorn_bias.py --out sinkhorn.json
```

* `synthetic_robustness.py` — Prop 5.5 / Cor. 5.6: outlier drift of the L2
  mean (linear in displacement) vs the W1/geometric-median objective
  (bounded). Current run: L2 drift 0.05 -> 4.76 as delta goes 1 -> 100,
  W1 drift saturates at ~0.23.
* `sinkhorn_bias.py` — Thm 5.6: |S_nu - W1| bias scaling with blur nu, and
  bounded Sinkhorn gradients for outliers vs linearly growing L2 gradients.

## Checkpoint-based geometry measurement (needs detectron2 + datasets)

```bash
# 1. dump per-proposal tensors for known and unknown splits
python tools/theory_validation/extract_features.py \
    --config-file configs/faster_rcnn_R_50_FPN_3x_opendet.yaml \
    --weights <checkpoint>.pth --dataset <voc-val-registration> \
    --source known --geometry-only --out geometry_known.pt
python tools/theory_validation/extract_features.py \
    --config-file configs/faster_rcnn_R_50_FPN_3x_opendet.yaml \
    --weights <checkpoint>.pth --dataset <coco-nonvoc-registration> \
    --source unknown --geometry-only --out geometry_unknown.pt

# 2. measure r, Delta, sigma_U^2, m_y, the bound exponent, event inclusion
python tools/theory_validation/measure_geometry.py \
    --known geometry_known.pt --unknown geometry_unknown.pt \
    --out geometry_<config>.json

# 3. across configs: Spearman correlation of the bound exponent with AOSE/WI
python tools/theory_validation/correlate_bound.py \
    --geometry-dir geometry_jsons/ --metrics metrics.json
```

The prediction (Section 7 of the note): the exponent `(Delta - 2r)^2 /
(2 sigma_U^2)` should rank-correlate **negatively** with AOSE and WI and
**positively** with AP_U across configurations (OD / OD-SN / OD-CWA /
ablations).

## Class-specific CWA option (paper-faithful objective)

`configs` flag `ANCHORLOSS.CLASS_SPECIFIC=True` switches
`AnchorwCrossEntropyLoss` from the original broadcast computation
(one Sinkhorn value per proposal, repeated over classes) to the per-class
objective stated in the paper, `L_CWA = sum_i W(L_i, A_{y_i})`. Default is
`False` (unchanged behaviour). Note: geomloss `p=1` is the *Euclidean* ground
cost, not L1 as the paper text states.

The verified training path is Faster R-CNN. The RetinaNet config exists but is
not validated and currently has integration errors:

```bash
python tools/train_net.py --num-gpus 8 \
    --config-file configs/faster_rcnn_R_50_FPN_3x_opendet_class_specific.yaml
```

`extract_features.py` stores the checkpoint's CWA anchor matrix in each dump,
and `measure_geometry.py` uses it automatically. Older dumps without anchor
metadata fall back to the simplex initialisation with a warning; re-extraction
is recommended for checkpoint-faithful measurements. An explicit `--anchors`
file still overrides dump metadata.

Proposal-to-GT IoU matching is performed after transforming annotation boxes
into the resized inference-image coordinates. Geometry statistics use only
GT-matched known proposals with labels `0..K-1` and unknown proposals with
labels `K` or greater. Known objects in mixed open-set evaluation splits and
unmatched/background proposals are excluded from the unknown-tail terms.
The `--geometry-only` extraction mode applies this partition before writing,
stores only tensors consumed by `measure_geometry.py`, and writes atomically;
this avoids multi-gigabyte dumps of unused RoI features while leaving the
extractor's original full-proposal dump behavior available without the flag.

## Which paper tables/figures these feed

* Robustness + bias tables: `robustness.json`, `sinkhorn.json` (directly plottable).
* Geometry table: one `geometry_<config>.json` row per configuration
  (r, Delta, sigma_U^2, exponent, separation/unknown-mean condition checks).
* Correlation figure: output of `correlate_bound.py` (exponent vs AOSE/WI
  scatter across configurations, Spearman rho).
* CWA ablation row: retrain with `ANCHORLOSS.CLASS_SPECIFIC=True` and compare
  WI / AOSE / mAP_K / AP_U against the broadcast baseline.
