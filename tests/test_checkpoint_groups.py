"""Restoring optimizer groups: an empty group gets its settings back, an incomplete real one is an error."""

import pytest
import torch

from dlt.train.checkpoint import refill_empty_groups


def _optimizer():
    w = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.AdamW([{"params": []}, {"params": [w]}], lr=1e-3, betas=(0.9, 0.95))
    return w, opt, [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups]


def test_an_empty_group_can_step_again():
    w, opt, before = _optimizer()
    del opt.param_groups[0]["betas"], opt.param_groups[0]["lr"]
    refill_empty_groups(opt, before)
    w.grad = torch.ones(2)
    opt.step()
    assert opt.param_groups[0]["betas"] == (0.9, 0.95)


def test_a_group_with_parameters_must_be_complete():
    _, opt, before = _optimizer()
    del opt.param_groups[1]["betas"]
    with pytest.raises(RuntimeError, match="betas"):
        refill_empty_groups(opt, before)
