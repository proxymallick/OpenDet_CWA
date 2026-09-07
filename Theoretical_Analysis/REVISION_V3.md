# v3.0 experimental revision

The current `main.tex` and compiled `main.pdf` incorporate the completed seed-42
class-specific Faster R-CNN run and the independent review from the project's
“Clone OpenDet CWA and read paper” chat. The old manuscript is preserved as
`main_v2_1.tex` and `main_v2_1.pdf`. No trained weights were changed.

## Added evidence

- All eight final evaluation rows, with VOC-only unknown AP correctly omitted.
- Actual spectral-hook classifier reconstruction, and 33 saved checkpoint-file
  norm audits (32 unique iteration endpoints, since final duplicates the last).
- Raw and centered anchor diagnostics on 230,091 known and 573,729 unknown
  GT-matched proposals, including radius sensitivity and nearest-anchor AUROC.
- 500 image-cluster bootstrap replicates for the known radius and unknown
  acceptance at a fixed radius. These are not seed-level intervals or deployed
  detection false-positive rates.
- Frequency-valid cross-entropy bounds computed from actual 20/82-way logits.
- Executable historical GeomLoss, CFL, UPL, head-hook, and CE equality checks.
- Four tables, two two-panel figures, input hashes, resolved training settings,
  reproducible scripts, and explicit limitations.

## Central finding

The final head has effective spectral norm 1.002828. Its score-norm constraint
forces every raw own-anchor distance to be at least 25.220, whereas the proposed
disjoint-ball argument needs a radius below 7.071. The measured 95th-percentile
radius is 43.586 (image-bootstrap interval 43.565–43.609), with gap -73.031.
This rules out that sufficient-condition explanation, not useful classification
or unknown detection. The raw distance has a large common-offset component;
centering reduces the radius but still does not produce a positive gap.

The manuscript is therefore reframed as an implementation-faithful theoretical
and empirical audit, rather than asserting that the run validates the original
separation guarantee. The default repeated-point objective is label-independent;
the corrected class-specific objective is Euclidean distance, not non-trivial
distributional transport. Existing toolkit bound fields are explicitly marked
uncertified to prevent their being reused as probabilistic guarantees.

## Reproduce

From the repository root, with PyTorch, NumPy, SciPy, Matplotlib, and pytest:

```bash
python tools/theory_validation/build_paper_results.py \
  --results vastai-results --out Theoretical_Analysis/results --bootstrap 500
python -m pytest tests/test_theory_validation.py tests/test_paper_results.py -q
cd Theoretical_Analysis
tectonic --keep-logs main.tex
```

For the historical numerical examples, separately use PyTorch 2.0.1 and
GeomLoss 0.2.5 and run `tools/theory_validation/check_implementation_math.py`.
The completed training used the direct `cdist` path; its recorded GeomLoss
version is not the basis of the historical solver examples.

## Still needed for stronger comparative submission

1. Matched OpenDet, default OD-CWA, and class-specific point-loss baselines,
   with multiple training seeds and the same schedule and portability fixes.
2. A trained scale/centering ablation testing whether removing the obstruction
   improves geometry and detection metrics. Post-hoc centering is not this test.
3. Separate-validation threshold calibration and held-out decision-level
   inclusion checks using boxes, GT associations, and post-NMS predictions.
4. Independent unknown compositions and uncertainty on comparative metrics.

These experiments were not fabricated, launched, or counted as completed.
The current draft does not establish SOTA improvement or a non-vacuous open-set
probability certificate. Conference competitiveness still depends on these
comparisons, novelty assessment, and venue-specific formatting/review.
