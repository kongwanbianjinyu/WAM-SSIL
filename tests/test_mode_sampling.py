"""Per-sample training modes (mode_sampling.py): one block-causal mask over [T, C, F, A], three
modes realised by per-sample attention masks and loss weights.

    video   F noised + scored, A at pure noise (absent)
    idm     F clean, A noised + scored, A reads C and F
    policy  F at pure noise (absent), A noised + scored, A reads C only
"""

from __future__ import annotations

import pytest
import torch

from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
from openwam.model.architectures.mode_sampling import (
    IDM,
    POLICY,
    VIDEO,
    normalize_mode_probs,
    normalize_mode_sampling,
    sample_modes,
)
from openwam.model.architectures.utils.mask_modes import (
    ACTION_SEES_VIDEO,
    ISOLATED,
    build_cross_modal_attention_mask,
    build_per_sample_cross_modal_attention_mask,
)
from tests.test_architecture_variants import _build_arch
from tests.test_mot_driver import _make_action_dit, _make_states, _VBFirstFrameDouble
from tests.test_openwam_trainer import _make_fake_loss_inputs

# ---------------------------------------------------------------------------
# config validation + sampling
# ---------------------------------------------------------------------------


def test_normalize_mode_probs():
    assert normalize_mode_probs(None) is None
    p = normalize_mode_probs({"policy": 2, "idm": 2})
    assert p.tolist() == pytest.approx([0.5, 0.5, 0.0])
    for bad in ({"vla": 1.0}, {"policy": -1.0, "video": 2.0}, {"policy": 0.0}, [0.4, 0.6]):
        with pytest.raises((ValueError, TypeError)):
            normalize_mode_probs(bad)


def test_normalize_mode_sampling_defaults_and_validation():
    assert normalize_mode_sampling(None) == {"idm_drop_proprio": True, "policy_proprio_dropout": 0.0}
    assert normalize_mode_sampling({"policy_proprio_dropout": 0.2})["policy_proprio_dropout"] == 0.2
    with pytest.raises(ValueError):
        normalize_mode_sampling({"policy_proprio_dropout": 1.5})
    with pytest.raises(ValueError):
        normalize_mode_sampling({"drop": True})


def test_sample_modes_follows_probabilities_and_forces_video_without_actions():
    torch.manual_seed(0)
    probs = torch.tensor([[0.4, 0.4, 0.2]] * 20000)
    ids = sample_modes(probs)
    frac = torch.bincount(ids, minlength=3).float() / len(ids)
    assert frac.tolist() == pytest.approx([0.4, 0.4, 0.2], abs=0.015)

    probs = torch.tensor([[0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [1.0, 0.0, 0.0]])
    has_action = torch.tensor([False, False, True])
    for _ in range(20):
        ids = sample_modes(probs, has_action)
        assert ids[:2].tolist() == [VIDEO, VIDEO] and ids[2].item() == POLICY
    with pytest.raises(ValueError, match="video mode"):
        sample_modes(torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([False]))


# ---------------------------------------------------------------------------
# per-sample masks
# ---------------------------------------------------------------------------


def test_per_sample_mask_gathers_each_mode_and_collapses_when_uniform():
    vb = _VBFirstFrameDouble(dim=32, num_layers=2, num_heads=4)
    Sv, Sa, ff = 6, 3, 2
    kw = dict(s_video=Sv, s_action=Sa, video_tokens_per_frame=ff, device=torch.device("cpu"))
    m = build_per_sample_cross_modal_attention_mask(vb, modes=[ISOLATED, ACTION_SEES_VIDEO, ISOLATED], **kw)
    assert m.shape == (3, 1, Sv + Sa, Sv + Sa)
    iso = build_cross_modal_attention_mask(vb, mode=ISOLATED, **kw)
    asv = build_cross_modal_attention_mask(vb, mode=ACTION_SEES_VIDEO, **kw)
    assert torch.equal(m[0, 0], iso) and torch.equal(m[1, 0], asv) and torch.equal(m[2, 0], iso)
    # The block-causal [C, F, A] reading of the two masks:
    for mask in (iso, asv):
        assert not mask[:ff, ff:].any()  # C reads only C
        assert not mask[:Sv, Sv:].any()  # neither C nor F reads A
    assert not iso[Sv:, ff:Sv].any() and asv[Sv:, :Sv].all()  # policy A: C only; idm A: C and F
    uniform = build_per_sample_cross_modal_attention_mask(vb, modes=[ISOLATED, ISOLATED], **kw)
    assert uniform.dim() == 2 and torch.equal(uniform, iso)


def _run_driver(driver, vb, ab, *, perturb_future: bool, modes=None, seed: int = 0):
    torch.manual_seed(seed)
    vstate, astate = _make_states(vb, ab, B=2, s_video=6, s_action=3)
    if perturb_future:  # token 0 is the first frame (1 token per frame in _make_states)
        g = torch.Generator().manual_seed(123)
        vstate.hidden_states = vstate.hidden_states.clone()
        vstate.hidden_states[:, 1:] += torch.randn(vstate.hidden_states[:, 1:].shape, generator=g)
    with torch.no_grad():
        vstate, astate = driver.run_joint_loop(vstate, astate, sample_attention_mask_modes=modes)
    return vstate.hidden_states, astate.payload.x_action


def test_policy_rows_cannot_reach_the_future_but_idm_rows_can():
    vb = _VBFirstFrameDouble(dim=32, num_layers=2, num_heads=4)
    ab = _make_action_dit(dim=32, num_heads=4, num_layers=2)
    ab.eval()
    driver = DualSystemMoTDriver(vb, ab, mot_checkpoint_mixed_attn=False, attention_mask_mode=ACTION_SEES_VIDEO)
    modes = [ISOLATED, ACTION_SEES_VIDEO]  # sample 0 = policy, sample 1 = idm
    v0, a0 = _run_driver(driver, vb, ab, perturb_future=False, modes=modes)
    v1, a1 = _run_driver(driver, vb, ab, perturb_future=True, modes=modes)
    assert torch.equal(a0[0], a1[0]), "the policy sample's actions must not depend on the future frames"
    assert not torch.allclose(a0[1], a1[1]), "the idm sample's actions must read the future frames"
    assert torch.equal(v0[:, 0], v1[:, 0]), "the context frame reads only itself in every mode"


def test_uniform_per_sample_modes_match_the_shared_mask_path():
    vb = _VBFirstFrameDouble(dim=32, num_layers=2, num_heads=4)
    ab = _make_action_dit(dim=32, num_heads=4, num_layers=2)
    ab.eval()
    shared = DualSystemMoTDriver(vb, ab, mot_checkpoint_mixed_attn=False, attention_mask_mode=ISOLATED)
    per_sample = DualSystemMoTDriver(vb, ab, mot_checkpoint_mixed_attn=False, attention_mask_mode=ACTION_SEES_VIDEO)
    va, aa = _run_driver(shared, vb, ab, perturb_future=False)
    vb_, ab_ = _run_driver(per_sample, vb, ab, perturb_future=False, modes=[ISOLATED, ISOLATED])
    assert torch.equal(aa, ab_) and torch.equal(va, vb_)


def test_driver_rejects_a_mode_list_of_the_wrong_length():
    vb = _VBFirstFrameDouble(dim=32, num_layers=2, num_heads=4)
    ab = _make_action_dit(dim=32, num_heads=4, num_layers=2)
    driver = DualSystemMoTDriver(vb, ab, mot_checkpoint_mixed_attn=False)
    with pytest.raises(ValueError, match="samples"):
        _run_driver(driver, vb, ab, perturb_future=False, modes=[ISOLATED])


# ---------------------------------------------------------------------------
# compute_loss
# ---------------------------------------------------------------------------

ACTION_DIM, T_ACTION, B = 7, 5, 6


def _self_attn_arch(**extra):
    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": ACTION_DIM,
        "bridge_interval": 1,
        "dim": 64,
        "ffn_dim": 128,
        "num_heads": 4,
        "attention_mask_mode": ACTION_SEES_VIDEO,
        "policy_attention_mask_mode": ISOLATED,
    }
    cfg.update(extra)
    arch = _build_arch("dual_system_self_attn", cfg, num_layers=2)
    arch.init_training_schedulers(1000)
    return arch


def _loss_inputs(arch, mode_probs, *, proprio=False):
    inputs = _make_fake_loss_inputs(B=B, action_dim=ACTION_DIM, T_action=T_ACTION, video_dim=64)
    text_dim = arch.action_backbone.text_dim
    inputs["context"] = torch.randn(B, 4, text_dim)
    inputs["context_mask"] = torch.ones(B, 4, dtype=torch.bool)
    inputs["seq_lens"] = torch.tensor([4] * B)
    inputs["mode_probs"] = torch.as_tensor(mode_probs, dtype=torch.float32).expand(B, 3).clone()
    if proprio:
        inputs["proprio"] = torch.randn(B, ACTION_DIM)
        inputs["proprio_mask"] = torch.ones(B, 1, dtype=torch.bool)
    return inputs


@pytest.mark.parametrize(
    "probs, video_zero, action_zero",
    [([0, 0, 1], False, True), ([1, 0, 0], True, False), ([0, 1, 0], True, False)],
    ids=["video", "policy", "idm"],
)
def test_each_mode_scores_only_its_own_group(probs, video_zero, action_zero):
    arch = _self_attn_arch()
    torch.manual_seed(0)
    out = arch.compute_loss(**_loss_inputs(arch, probs), actions=torch.randn(B, T_ACTION, ACTION_DIM))
    assert (out["loss_video"].item() == 0.0) == video_zero
    assert (out["loss_action"].item() == 0.0) == action_zero
    extra = out["extra"]
    assert extra[f"mode_frac_{['policy', 'idm', 'video'][probs.index(1)]}"] == 1.0
    assert extra["loss_action_part_policy"] + extra["loss_action_part_idm"] == pytest.approx(out["loss_action"].item())


def test_modes_route_masks_noise_and_proprio_per_sample(monkeypatch):
    arch = _self_attn_arch()
    seen = {}
    real_forward = type(arch).forward

    def spy(self, noisy_actions, action_timestep, **kw):
        seen["modes"] = list(kw.get("sample_attention_mask_modes") or [])
        seen["video_t"] = kw["timestep"].clone()
        seen["action_t"] = action_timestep.clone()
        seen["proprio_mask"] = kw.get("_proprio_sample_mask").clone()
        return real_forward(self, noisy_actions, action_timestep, **kw)

    monkeypatch.setattr(type(arch), "forward", spy)
    torch.manual_seed(1)
    inputs = _loss_inputs(arch, [1 / 3, 1 / 3, 1 / 3], proprio=True)
    from openwam.model.architectures import mode_sampling

    ids = torch.tensor([POLICY, IDM, VIDEO, POLICY, IDM, VIDEO])
    monkeypatch.setattr("openwam.model.architectures.base.sample_modes", lambda probs, has_action: ids)
    arch.compute_loss(**inputs, actions=torch.randn(B, T_ACTION, ACTION_DIM))
    assert seen["modes"] == [ISOLATED, ACTION_SEES_VIDEO, ACTION_SEES_VIDEO] * 2
    vt, at = seen["video_t"], seen["action_t"]
    assert torch.all(vt[ids == POLICY] == arch.video_backbone.scheduler.timesteps[0])  # F absent: pure noise
    assert torch.all(vt[ids == IDM] == 0)  # F clean
    assert torch.all(at[ids == VIDEO] == arch.action_backbone.scheduler.timesteps[0])  # A absent: pure noise
    keep = seen["proprio_mask"].view(-1)
    assert keep.tolist() == [True, False, True, True, False, True]  # idm never sees the robot state
    assert mode_sampling.MODES == ("policy", "idm", "video")


def test_pure_noise_is_grid_index_zero_on_both_schedulers():
    arch = _self_attn_arch()
    assert float(arch.video_backbone.scheduler.sigmas[0]) == pytest.approx(1.0)
    assert float(arch.action_backbone.scheduler.sigmas[0]) == pytest.approx(1.0)


def test_policy_proprio_dropout_only_touches_policy_samples(monkeypatch):
    arch = _self_attn_arch()
    arch.set_training_runtime(mode_sampling={"idm_drop_proprio": False, "policy_proprio_dropout": 1.0})
    seen = {}
    real_forward = type(arch).forward

    def spy(self, noisy_actions, action_timestep, **kw):
        seen["proprio_mask"] = kw.get("_proprio_sample_mask").clone()
        return real_forward(self, noisy_actions, action_timestep, **kw)

    monkeypatch.setattr(type(arch), "forward", spy)
    ids = torch.tensor([POLICY, IDM, VIDEO, POLICY, IDM, VIDEO])
    monkeypatch.setattr("openwam.model.architectures.base.sample_modes", lambda probs, has_action: ids)
    inputs = _loss_inputs(arch, [1 / 3, 1 / 3, 1 / 3], proprio=True)
    for key in ("max_timestep_boundary", "min_timestep_boundary"):
        inputs.pop(key)
    arch.compute_loss(**inputs, actions=torch.randn(B, T_ACTION, ACTION_DIM))
    assert seen["proprio_mask"].view(-1).tolist() == [False, True, True, False, True, True]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"timestep_sampling": {"mode": "edges", "edge_probs": {"diag": 1.0}}}, "mode=full"),
        ({"route_fdm": torch.ones(B, dtype=torch.bool)}, "route=fdm"),
        ({"lambda_action": 0.0}, "action stream"),
    ],
)
def test_modes_refuse_incompatible_settings(kwargs, match):
    arch = _self_attn_arch()
    with pytest.raises(ValueError, match=match):
        arch.compute_loss(**_loss_inputs(arch, [1, 0, 0]), actions=torch.randn(B, T_ACTION, ACTION_DIM), **kwargs)


def test_modes_refuse_action_supervised_fraction():
    arch = _self_attn_arch()
    arch.set_training_runtime(action_supervised_fraction=0.5)
    with pytest.raises(ValueError, match="action_supervised_fraction"):
        arch.compute_loss(**_loss_inputs(arch, [1, 0, 0]), actions=torch.randn(B, T_ACTION, ACTION_DIM))


def test_modes_need_a_base_mask_whose_actions_read_the_video():
    arch = _self_attn_arch(attention_mask_mode="video_sees_action")
    with pytest.raises(ValueError, match="idm"):
        arch.compute_loss(**_loss_inputs(arch, [1, 0, 0]), actions=torch.randn(B, T_ACTION, ACTION_DIM))


def test_policy_mask_must_keep_actions_on_the_first_frame():
    with pytest.raises(ValueError, match="first frame"):
        _self_attn_arch(policy_attention_mask_mode="mutual")


def test_no_modes_leaves_the_upstream_objective_unchanged():
    arch = _self_attn_arch()
    inputs = _loss_inputs(arch, [1, 0, 0])
    inputs.pop("mode_probs")
    torch.manual_seed(3)
    out = arch.compute_loss(**inputs, actions=torch.randn(B, T_ACTION, ACTION_DIM))
    assert out["loss_video"].item() > 0 and out["loss_action"].item() > 0
    assert "extra" not in out


def test_prepare_inputs_stacks_mode_probs_and_requires_every_source_to_declare_them():
    from tests.test_prepare_inputs_proprio_mask import _make_sample, _StubArch

    arch = _StubArch()
    a, b = _make_sample(), _make_sample()
    a["mode_probs"] = torch.tensor([0.4, 0.4, 0.2])
    b["mode_probs"] = torch.tensor([0.0, 0.0, 1.0])
    inputs = arch.prepare_inputs([a, b])
    assert inputs["mode_probs"].shape == (2, 3)
    assert inputs["mode_probs"][1].tolist() == [0.0, 0.0, 1.0]
    assert "mode_probs" not in arch.prepare_inputs([_make_sample(), _make_sample()])
    with pytest.raises(ValueError, match="every source"):
        arch.prepare_inputs([a, _make_sample()])


# ---------------------------------------------------------------------------
# deploy: the fast policy runs under the policy mask
# ---------------------------------------------------------------------------


def test_deploy_vla_switches_to_the_policy_mask_and_restores():
    arch = _self_attn_arch()
    assert arch.attention_mask_mode_for_denoise("vla") == ISOLATED
    assert arch.attention_mask_mode_for_denoise("sync") is None
    assert arch.attention_mask_mode_for_denoise("idm") is None
    driver = arch.mot_driver
    with arch.attention_mask_mode_override(ISOLATED):
        assert driver.attention_mask_mode == ISOLATED
    assert driver.attention_mask_mode == ACTION_SEES_VIDEO
    plain = _self_attn_arch(policy_attention_mask_mode=None)
    assert plain.attention_mask_mode_for_denoise("vla") is None


# ---------------------------------------------------------------------------
# freezing the video weights must not cut the gradient path through them (NAVA-WAM stage 1)
# ---------------------------------------------------------------------------


def _differentiable_mock(dim=64, num_layers=2, num_heads=4):
    """Mock video backbone whose state passes through its own (freezable) weights."""
    from torch import nn

    from tests.test_openwam_trainer import _MockVideoBackbone

    class _DiffMock(_MockVideoBackbone):
        def __init__(self):
            super().__init__(dim=dim, num_layers=num_layers, num_heads=num_heads)
            self._head = nn.Linear(dim, 16)

        def post_attn_at_layer(self, layer_id, state, attn_out, post_state):
            state.hidden_states = self._dit(post_state["residual"] + attn_out)
            return state

        def finalize(self, state):
            B, f, h, w = state.hidden_states.shape[0], state.grid_frames, state.grid_height, state.grid_width
            return self._head(state.hidden_states).view(B, f, h, w, 16).permute(0, 4, 1, 2, 3)

    return _DiffMock()


def _action_grad_after_video_mode_step(mask, freeze):
    arch = _self_attn_arch(attention_mask_mode=mask)
    arch.video_backbone = _differentiable_mock()
    arch.build_mot_driver()
    getattr(arch, freeze)(["video_backbone"])
    torch.manual_seed(0)
    out = arch.compute_loss(**_loss_inputs(arch, [0, 0, 1]), actions=torch.randn(B, T_ACTION, ACTION_DIM))
    out["loss"].backward()
    assert all(p.grad is None or not p.grad.abs().sum() for p in arch.video_backbone.parameters())
    return sum(float(p.grad.abs().sum()) for p in arch.action_backbone.parameters() if p.grad is not None)


def test_weights_only_freeze_keeps_the_video_loss_reaching_the_action_expert():
    assert _action_grad_after_video_mode_step("mutual", "freeze_parameters") > 0.0


def test_no_grad_freeze_cuts_the_path_nava_stage_one_needs():
    """The bug found on the first NV1 run: model.freeze wraps every DiT forward in no_grad."""
    assert _action_grad_after_video_mode_step("mutual", "freeze_modules") == 0.0


def test_block_causal_video_mode_never_trains_the_action_expert():
    assert _action_grad_after_video_mode_step("action_sees_video", "freeze_parameters") == 0.0
