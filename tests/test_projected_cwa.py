"""Projection is across all score columns, independently for each proposal."""
import importlib.util
from pathlib import Path

import torch
import pytest

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("anchor_module", root / "opendet2/modeling/losses/anchor_loss.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_projected_cwa_value_gradient_and_eligibility():
    kwargs = dict(num_classes=81, num_known_classes=20, class_specific=True, centered=True)
    control = module.AnchorwCrossEntropyLoss(**kwargs).double()
    model = module.AnchorwCrossEntropyLoss(**kwargs, project_logits=True).double()
    x = torch.randn(4, 82, generator=torch.Generator().manual_seed(42), dtype=torch.double).requires_grad_()
    y = torch.tensor([0, 19, 80, 81])
    shift = x.new_tensor([17, -9, 4, 2])[:, None]
    val = model(x, y)
    diff = x[:2] - model.anchors[y[:2]]
    expected = (diff - diff.mean(-1, keepdim=True)).norm(dim=-1).mean() * model.anchor_weight * model.loss_weight
    torch.testing.assert_close(val, expected)
    torch.testing.assert_close(val, model(x + shift, y))
    grad, = torch.autograd.grad(val, x)
    ref, = torch.autograd.grad(expected, x)
    torch.testing.assert_close(grad, ref)
    torch.testing.assert_close(grad.sum(-1), torch.zeros_like(grad[:, 0]))
    assert grad[2:].count_nonzero() == 0
    assert not torch.allclose(control(x, y), control(x + shift, y))


@pytest.mark.parametrize("centered,specific", [(False, True), (True, False)])
def test_reject_invalid_projected_config(centered, specific):
    with pytest.raises(ValueError):
        module.AnchorwCrossEntropyLoss(centered=centered, class_specific=specific, project_logits=True)
