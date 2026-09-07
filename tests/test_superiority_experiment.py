import importlib.util
import json
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "superiority_experiment", ROOT / "tools/superiority/experiment.py")
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)


def test_frozen_matrix_has_matched_variants_and_joint_rule():
    matrix = json.loads(
        (ROOT / "configs/experiments/superiority_matrix.json").read_text())
    assert matrix["seeds"] == [42, 43, 44]
    assert set(matrix["variants"]) == {
        "opendet", "sn_only", "broadcast_v5", "class_specific_v5",
        "centered_v5", "class_specific_v2",
    }
    assert matrix["primary_comparison"].startswith("centered_v5 versus opendet")
    assert matrix["superiority_rule"]["aose_per_1k_relative_reduction"] == 0.05


def test_centered_anchor_checkpoint_gate(tmp_path):
    d = 21
    raw = torch.diag(torch.full((d,), 5.0))
    raw = torch.where(raw != 0, raw, torch.tensor(-5.0))
    anchors = raw - raw.mean(0, keepdim=True)
    model = {
        "roi_heads.box_predictor.cls_score.weight_orig": torch.eye(d),
        "roi_heads.box_predictor.cls_score.weight_u": torch.ones(d),
        "roi_heads.box_predictor.cls_score.weight_v": torch.ones(d),
        "roi_heads.box_predictor.anchor_loss.anchors": anchors,
    }
    path = tmp_path / "model_final.pth"
    torch.save({"model": model, "iteration": 19}, path)
    expected = dict(spectral_norm=True, anchor_enabled=True,
                    class_specific=True, anchor_value=5.0,
                    anchor_centered=True)
    _, errors = E.validate_checkpoint(path, expected, 20)
    assert errors == []

    model["roi_heads.box_predictor.anchor_loss.anchors"] = raw
    torch.save({"model": model, "iteration": 19}, path)
    _, errors = E.validate_checkpoint(path, expected, 20)
    assert "anchor values/centering do not match manifest" in errors


def test_disabled_anchor_checkpoint_does_not_require_anchor_tensor(tmp_path):
    path = tmp_path / "model_final.pth"
    torch.save({"model": {
        "roi_heads.box_predictor.cls_score.weight": torch.eye(21),
    }, "iteration": 19}, path)
    expected = dict(spectral_norm=False, anchor_enabled=False,
                    class_specific=False, anchor_value=5.0,
                    anchor_centered=False)
    _, errors = E.validate_checkpoint(path, expected, 20)
    assert errors == []


def test_paired_interval_requires_evidence_not_just_positive_mean():
    mean, low, high = E.paired_interval([0.10, 0.08, 0.12])
    assert mean == pytest.approx(0.10)
    assert 0 < low < mean < high
    noisy = E.paired_interval([0.30, -0.10, 0.08])
    assert noisy[0] > 0
    assert noisy[1] < 0
