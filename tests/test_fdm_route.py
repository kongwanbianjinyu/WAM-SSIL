"""Per-sample fdm routing in BaseArchitecture.compute_loss (UniWAM Slow-to-Fast, phase 1 A2).

A source configured with ``route: fdm`` marks its samples ``route_fdm``; compute_loss then puts
their actions on the clean edge (sigma_a = 0) as conditioning and drops their action loss, while
the video loss stays -- the same treatment the edge sampler gives its fdm path.
"""

import torch

from tests.test_edge_sampling import _tiny_arch_and_inputs


def test_all_routed_samples_train_video_only():
    arch, inputs, actions = _tiny_arch_and_inputs()
    route = torch.ones(actions.shape[0], dtype=torch.bool)
    out = arch.compute_loss(**dict(inputs), route_fdm=route, actions=actions)
    assert out["loss_action"].item() == 0.0
    assert out["loss_video"].item() > 0.0
    assert out["extra"]["fdm_route_frac"] == 1.0


def test_routed_samples_condition_but_carry_no_action_loss():
    arch, inputs, actions = _tiny_arch_and_inputs()
    B = actions.shape[0]
    route = torch.tensor([True, False] * (B // 2))
    perturbed = actions.clone()
    perturbed[route] += 5.0
    torch.manual_seed(11)
    a = arch.compute_loss(**dict(inputs), route_fdm=route, actions=actions.clone())
    torch.manual_seed(11)
    b = arch.compute_loss(**dict(inputs), route_fdm=route, actions=perturbed)
    assert a["loss_action"].item() > 0.0
    assert torch.allclose(a["loss_action"], b["loss_action"]), "routed actions must not enter the action loss"
    assert a["extra"]["fdm_route_frac"] == 0.5


def test_no_route_leaves_full_mode_unchanged():
    arch, inputs, actions = _tiny_arch_and_inputs()
    torch.manual_seed(3)
    ref = arch.compute_loss(**dict(inputs), actions=actions.clone())
    torch.manual_seed(3)
    out = arch.compute_loss(**dict(inputs), route_fdm=None, actions=actions.clone())
    assert torch.allclose(ref["loss"], out["loss"])
    assert "extra" not in out
