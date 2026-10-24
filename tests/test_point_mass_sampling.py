"""Simple-WAM + IDM point-mass sampling (point_mass_sampling.py): one attention mask
(action_sees_video), three per-sample types on the video noise axis.

    deploy    tau = 1 (pure noise), full context (proprio dropout)     L_act + w1 * L_vid
    idm       tau = idm_video_sigma (0 = clean), local context         L_act
    interior  the upstream full-plane draw, full context               L_act + L_vid
"""

from __future__ import annotations

import pytest
import torch

from openwam.model.architectures.edge_sampling import normalize_timestep_sampling
from openwam.model.architectures.point_mass_sampling import (
    DEFAULTS,
    DEPLOY,
    IDM,
    INTERIOR,
    TYPES,
    normalize_point_mass_config,
    normalize_type_probs,
    sample_types,
)
from openwam.model.architectures.utils.mask_modes import ACTION_SEES_VIDEO
from tests.test_architecture_variants import _build_arch
from tests.test_openwam_trainer import _make_fake_loss_inputs

ACTION_DIM, T_ACTION, B, L_CTX = 7, 5, 6, 4
FORCED = torch.tensor([DEPLOY, IDM, INTERIOR, DEPLOY, IDM, INTERIOR])

# ---------------------------------------------------------------------------
# config validation + sampling
# ---------------------------------------------------------------------------


def test_normalize_type_probs():
    assert normalize_type_probs(None) is None
    assert normalize_type_probs({"deploy": 2, "interior": 2}).tolist() == pytest.approx([0.5, 0.0, 0.5])
    for bad in ({"vla": 1.0}, {"deploy": -1.0, "idm": 2.0}, {"idm": 0.0}, [0.4, 0.6]):
        with pytest.raises((ValueError, TypeError)):
            normalize_type_probs(bad)


def test_point_mass_config_defaults_and_validation():
    cfg = normalize_timestep_sampling({"mode": "point_mass"})
    assert cfg["mode"] == "point_mass"
    assert cfg["type_probs"] == pytest.approx([0.45, 0.15, 0.40])
    assert (cfg["tau1_video_weight"], cfg["idm_video_sigma"]) == (1.0, 0.0)
    assert (cfg["idm_null_context"], cfg["deploy_proprio_dropout"]) == (1.0, 0.2)
    assert set(DEFAULTS) | {"mode"} == set(cfg)
    custom = normalize_point_mass_config({"type_probs": {"deploy": 1, "idm": 1}, "idm_video_sigma": 0.05})
    assert custom["type_probs"] == pytest.approx([0.5, 0.5, 0.0]) and custom["idm_video_sigma"] == 0.05
    for bad in (
        {"tau1_video_weight": -1.0},
        {"idm_video_sigma": 1.0},
        {"idm_null_context": 1.5},
        {"deploy_proprio_dropout": -0.1},
        {"type_probs": {"idm": 0.0}},
    ):
        with pytest.raises(ValueError):
            normalize_point_mass_config(bad)


def test_other_modes_ignore_the_point_mass_keys():
    assert normalize_timestep_sampling({"mode": "full", "type_probs": {"deploy": 1.0}}) == {"mode": "full"}


def test_sample_types_follows_probabilities_and_never_gives_idm_without_actions():
    torch.manual_seed(0)
    ids = sample_types(torch.tensor([[0.45, 0.15, 0.40]] * 20000))
    frac = torch.bincount(ids, minlength=3).float() / len(ids)
    assert frac.tolist() == pytest.approx([0.45, 0.15, 0.40], abs=0.015)

    has_action = torch.tensor([False] * 20000)
    ids = sample_types(torch.tensor([[0.45, 0.15, 0.40]] * 20000), has_action)
    frac = torch.bincount(ids, minlength=3).float() / len(ids)
    assert frac[IDM] == 0.0 and frac[DEPLOY].item() == pytest.approx(0.45 / 0.85, abs=0.015)
    with pytest.raises(ValueError, match="idm"):
        sample_types(torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([False]))
    assert TYPES == ("deploy", "idm", "interior")


# ---------------------------------------------------------------------------
# compute_loss
# ---------------------------------------------------------------------------


def _arch(**ts):
    cfg = {
        "framework": "dual_system",
        "variant": "joint_self_attn",
        "action_dim": ACTION_DIM,
        "bridge_interval": 1,
        "dim": 64,
        "ffn_dim": 128,
        "num_heads": 4,
        "attention_mask_mode": ACTION_SEES_VIDEO,
    }
    arch = _build_arch("dual_system_self_attn", cfg, num_layers=2)
    arch.init_training_schedulers(1000)
    arch.set_training_runtime(timestep_sampling={"mode": "point_mass", **ts})
    text_dim = arch.action_backbone.text_dim
    empty = torch.full((1, L_CTX, text_dim), 7.0)
    arch.null_prompt_context = lambda: (empty, torch.tensor([1]))
    return arch


def _inputs(arch, *, proprio=True):
    inputs = _make_fake_loss_inputs(B=B, action_dim=ACTION_DIM, T_action=T_ACTION, video_dim=64)
    inputs["context"] = torch.randn(B, L_CTX, arch.action_backbone.text_dim)
    inputs["context_mask"] = torch.ones(B, L_CTX, dtype=torch.bool)
    inputs["seq_lens"] = torch.tensor([L_CTX] * B)
    inputs["timestep_sampling"] = arch._timestep_sampling
    if proprio:
        inputs["proprio"] = torch.randn(B, ACTION_DIM)
        inputs["proprio_mask"] = torch.ones(B, 1, dtype=torch.bool)
    return inputs


def _spy(monkeypatch, arch, types=FORCED):
    seen = {}
    real_forward = type(arch).forward

    def spy(self, noisy_actions, action_timestep, **kw):
        seen["video_t"] = kw["timestep"].clone()
        seen["action_t"] = action_timestep.clone()
        seen["latents"] = kw["latents"].clone()
        seen["context"] = kw["context"].clone()
        seen["seq_lens"] = kw["seq_lens"].clone()
        seen["context_mask"] = kw["context_mask"].clone()
        seen["proprio_mask"] = kw["_proprio_sample_mask"].clone()
        seen["modes"] = kw.get("sample_attention_mask_modes")
        return real_forward(self, noisy_actions, action_timestep, **kw)

    monkeypatch.setattr(type(arch), "forward", spy)
    if types is not None:
        monkeypatch.setattr("openwam.model.architectures.base.sample_tau_types", lambda probs, has_action: types)
    return seen


def test_types_route_noise_context_and_proprio(monkeypatch):
    arch = _arch(deploy_proprio_dropout=1.0)
    seen = _spy(monkeypatch, arch)
    inputs = _inputs(arch)
    ctx = inputs["context"].clone()
    torch.manual_seed(0)
    arch.compute_loss(**inputs, actions=torch.randn(B, T_ACTION, ACTION_DIM))

    vt = seen["video_t"]
    deploy, idm, interior = FORCED == DEPLOY, FORCED == IDM, FORCED == INTERIOR
    assert torch.all(vt[deploy] == arch.video_backbone.scheduler.timesteps[0])  # pure noise
    assert torch.all(vt[idm] == 0)  # the recorded video, clean
    assert torch.equal(seen["latents"][idm, :, 1:], inputs["input_latents"][idm, :, 1:])
    assert seen["modes"] is None, "one attention mask for every type"
    # local context: idm rows get the empty prompt, everything else keeps its instruction
    assert torch.all(seen["context"][idm] == 7.0) and torch.equal(seen["context"][~idm], ctx[~idm])
    assert seen["seq_lens"].tolist() == [L_CTX, 1, L_CTX, L_CTX, 1, L_CTX]
    assert seen["context_mask"][idm].tolist() == [[True, False, False, False]] * 2
    # proprio: idm never, deploy at dropout 1.0 never, interior always
    assert seen["proprio_mask"].view(-1).tolist() == [False, False, True, False, False, True]


def test_full_context_idm_keeps_prompt_and_proprio(monkeypatch):
    arch = _arch(idm_null_context=0.0, deploy_proprio_dropout=0.0)
    seen = _spy(monkeypatch, arch)
    inputs = _inputs(arch)
    ctx = inputs["context"].clone()
    arch.compute_loss(**inputs, actions=torch.randn(B, T_ACTION, ACTION_DIM))
    assert torch.equal(seen["context"], ctx) and seen["seq_lens"].tolist() == [L_CTX] * B
    assert seen["proprio_mask"].view(-1).tolist() == [True] * B


def test_idm_video_sigma_noises_the_recorded_video(monkeypatch):
    arch = _arch(idm_video_sigma=0.05)
    seen = _spy(monkeypatch, arch)
    arch.compute_loss(**_inputs(arch), actions=torch.randn(B, T_ACTION, ACTION_DIM))
    assert torch.allclose(seen["video_t"][FORCED == IDM], torch.tensor(50.0))


@pytest.mark.parametrize(
    "probs, w1, video_zero, action_zero",
    [
        ({"deploy": 1.0}, 0.0, True, False),  # BSMNTW/mock weight replaced by w1 = 0
        ({"deploy": 1.0}, 1.0, False, False),
        ({"idm": 1.0}, 1.0, True, False),  # clean video is conditioning, not a target
        ({"interior": 1.0}, 0.0, False, False),  # w1 touches only tau = 1
    ],
    ids=["deploy-w0", "deploy-w1", "idm", "interior"],
)
def test_each_type_scores_its_losses(probs, w1, video_zero, action_zero):
    arch = _arch(type_probs=probs, tau1_video_weight=w1)
    torch.manual_seed(0)
    out = arch.compute_loss(**_inputs(arch), actions=torch.randn(B, T_ACTION, ACTION_DIM))
    assert (out["loss_video"].item() == 0.0) == video_zero
    assert (out["loss_action"].item() == 0.0) == action_zero
    name = next(iter(probs))
    assert out["extra"][f"tau_frac_{name}"] == 1.0


def test_loss_parts_sum_to_the_totals(monkeypatch):
    arch = _arch(tau1_video_weight=2.0)
    _spy(monkeypatch, arch)
    torch.manual_seed(2)
    out = arch.compute_loss(**_inputs(arch), actions=torch.randn(B, T_ACTION, ACTION_DIM))
    ex = out["extra"]
    assert sum(ex[f"tau_frac_{t}"] for t in TYPES) == pytest.approx(1.0)
    assert ex["null_ctx_frac"] == pytest.approx(2 / 6)
    assert ex["loss_video_part_deploy"] + ex["loss_video_part_interior"] == pytest.approx(out["loss_video"].item(), rel=1e-5)
    assert sum(ex[f"loss_action_part_{t}"] for t in TYPES) == pytest.approx(out["loss_action"].item(), rel=1e-5)


def test_video_only_samples_never_take_idm(monkeypatch):
    import openwam.model.architectures.base as base_mod

    arch = _arch(type_probs={"idm": 0.5, "interior": 0.5})
    seen = _spy(monkeypatch, arch, types=None)
    drawn = []

    def record(probs, has_action):
        ids = base_mod.sample_tau_types.__wrapped__(probs, has_action)
        drawn.append(ids)
        return ids

    record.__wrapped__ = base_mod.sample_tau_types
    monkeypatch.setattr(base_mod, "sample_tau_types", record)
    inputs = _inputs(arch)
    is_pad = torch.zeros(B, T_ACTION, ACTION_DIM, dtype=torch.bool)
    is_pad[:3] = True  # samples 0-2 carry no action label
    for seed in range(10):
        torch.manual_seed(seed)
        arch.compute_loss(**dict(inputs, action_is_pad=is_pad), actions=torch.randn(B, T_ACTION, ACTION_DIM))
    ids = torch.stack(drawn)
    assert torch.all(ids[:, :3] == INTERIOR), "a video-only sample cannot sit at the clean idm point"
    assert bool((ids[:, 3:] == IDM).any()), "labelled samples still draw idm"
    assert torch.all(seen["action_t"][:3] == arch.action_backbone.scheduler.timesteps[0])  # A pinned at noise


def test_source_type_probs_override_the_config_default(monkeypatch):
    arch = _arch(type_probs={"interior": 1.0})
    seen = _spy(monkeypatch, arch, types=None)
    inputs = _inputs(arch)
    inputs["tau_type_probs"] = torch.tensor([[1.0, 0.0, 0.0]] * B)
    arch.compute_loss(**inputs, actions=torch.randn(B, T_ACTION, ACTION_DIM))
    assert torch.all(seen["video_t"] == arch.video_backbone.scheduler.timesteps[0])


def test_point_mass_refuses_incompatible_settings():
    arch = _arch()
    acts = torch.randn(B, T_ACTION, ACTION_DIM)
    inputs = _inputs(arch)
    inputs["mode_probs"] = torch.tensor([[1.0, 0.0, 0.0]] * B)
    with pytest.raises(ValueError, match="per-sample modes"):
        arch.compute_loss(**inputs, actions=acts)
    with pytest.raises(ValueError, match="action stream"):
        arch.compute_loss(**_inputs(arch), actions=acts, lambda_action=0.0)
    plain = _inputs(arch)
    plain["timestep_sampling"] = {"mode": "full"}
    plain["tau_type_probs"] = torch.tensor([[1.0, 0.0, 0.0]] * B)
    with pytest.raises(ValueError, match="tau_types"):
        arch.compute_loss(**plain, actions=acts)


def test_idm_samples_train_the_video_expert_only_through_the_action_loss():
    """tau = 0 has no video loss; the action loss still reaches the video weights through A -> V."""
    from tests.test_mode_sampling import _differentiable_mock

    arch = _arch(type_probs={"idm": 1.0})
    arch.video_backbone = _differentiable_mock()
    arch.build_mot_driver()
    torch.manual_seed(0)
    out = arch.compute_loss(**_inputs(arch), actions=torch.randn(B, T_ACTION, ACTION_DIM))
    assert out["loss_video"].item() == 0.0
    out["loss"].backward()
    grad = sum(float(p.grad.abs().sum()) for p in arch.video_backbone._dit.parameters() if p.grad is not None)
    assert grad > 0.0


# ---------------------------------------------------------------------------
# helpers + plumbing
# ---------------------------------------------------------------------------


def test_null_prompt_inputs_replaces_only_the_selected_rows():
    arch = _arch()
    inputs = _inputs(arch)
    null = torch.tensor([True, False, False, False, False, True])
    out = arch.null_prompt_inputs(inputs, null)
    assert torch.all(out["context"][null] == 7.0) and torch.equal(out["context"][~null], inputs["context"][~null])
    assert out["seq_lens"].tolist() == [1, L_CTX, L_CTX, L_CTX, L_CTX, 1]
    assert out["context_mask"][0].tolist() == [True, False, False, False] and bool(out["context_mask"][1].all())
    arch.null_prompt_context = lambda: (torch.zeros(1, L_CTX + 2, arch.action_backbone.text_dim), torch.tensor([L_CTX + 1]))
    with pytest.raises(ValueError, match="empty prompt"):
        arch.null_prompt_inputs(inputs, null)


def test_null_prompt_context_is_encoded_once():
    from openwam.model.architectures.base import BaseWAMArchitecture

    arch = _arch()
    del arch.null_prompt_context  # back to the class method
    calls = []

    def encode(prompts):
        calls.append(list(prompts))
        return torch.ones(1, L_CTX, 3), torch.tensor([1])

    arch.video_backbone.encode_prompts = encode
    first = BaseWAMArchitecture.null_prompt_context(arch)
    second = BaseWAMArchitecture.null_prompt_context(arch)
    assert calls == [[""]] and first[0] is second[0]


def test_prepare_inputs_stacks_tau_type_probs_and_requires_every_source_to_declare_them():
    from tests.test_prepare_inputs_proprio_mask import _make_sample, _StubArch

    arch = _StubArch()
    a, b = _make_sample(), _make_sample()
    a["tau_type_probs"] = torch.tensor([0.45, 0.15, 0.40])
    b["tau_type_probs"] = torch.tensor([0.5, 0.0, 0.5])
    inputs = arch.prepare_inputs([a, b])
    assert inputs["tau_type_probs"].shape == (2, 3)
    assert inputs["tau_type_probs"][1].tolist() == [0.5, 0.0, 0.5]
    assert "tau_type_probs" not in arch.prepare_inputs([_make_sample(), _make_sample()])
    with pytest.raises(ValueError, match="every source"):
        arch.prepare_inputs([a, _make_sample()])


def test_deploy_vla_runs_under_the_training_mask():
    """No separate policy mask: the fast policy is the deploy type of the same action_sees_video model."""
    arch = _arch()
    assert arch.attention_mask_mode_for_denoise("vla") is None
    assert arch.mot_driver.attention_mask_mode == ACTION_SEES_VIDEO


# ---------------------------------------------------------------------------
# action_loss_types: pseudo-labelled clips score their actions on deploy only
# ---------------------------------------------------------------------------

DEPLOY_ONLY = torch.tensor([True, False, False])


def _masked_inputs(arch):
    inputs = _inputs(arch)
    inputs["action_type_mask"] = torch.stack([DEPLOY_ONLY] * 3 + [torch.ones(3, dtype=torch.bool)] * 3)
    return inputs


def test_unscored_types_become_video_only_samples(monkeypatch):
    arch = _arch()
    types = torch.tensor([DEPLOY, INTERIOR, INTERIOR, DEPLOY, IDM, INTERIOR])
    seen = _spy(monkeypatch, arch, types=types)
    acts = torch.randn(B, T_ACTION, ACTION_DIM)
    masked = _masked_inputs(arch)
    # the same samples with those two clips' labels marked as padding instead
    pad = torch.zeros(B, T_ACTION, ACTION_DIM, dtype=torch.bool)
    pad[1:3] = True
    ref_inputs = {k: v for k, v in masked.items() if k != "action_type_mask"} | {"action_is_pad": pad}
    torch.manual_seed(5)
    out = arch.compute_loss(**masked, actions=acts)
    pure = arch.action_backbone.scheduler.timesteps[0]
    assert torch.all(seen["action_t"][1:3] == pure), "a pseudo-labelled clip drawn at interior keeps its actions at pure noise"
    assert out["extra"]["action_free_frac"] == pytest.approx(2 / 6)
    # identical draws, identical loss
    torch.manual_seed(5)
    ref = arch.compute_loss(**ref_inputs, actions=acts)
    assert out["loss_action"].item() == pytest.approx(ref["loss_action"].item(), rel=1e-6)
    assert out["loss_video"].item() == pytest.approx(ref["loss_video"].item(), rel=1e-6)
    ex = out["extra"]
    assert sum(ex[f"loss_action_part_{t}"] for t in TYPES) == pytest.approx(out["loss_action"].item(), rel=1e-5)


def test_sources_that_do_not_score_idm_never_draw_it(monkeypatch):
    import openwam.model.architectures.base as base_mod

    arch = _arch()
    _spy(monkeypatch, arch, types=None)
    drawn = []
    real = base_mod.sample_tau_types

    def record(probs, has_action):
        ids = real(probs, has_action)
        drawn.append(ids)
        return ids

    monkeypatch.setattr(base_mod, "sample_tau_types", record)
    inputs = _masked_inputs(arch)
    inputs["tau_type_probs"] = torch.tensor([[0.3, 0.4, 0.3]] * B)
    for seed in range(12):
        torch.manual_seed(seed)
        arch.compute_loss(**inputs, actions=torch.randn(B, T_ACTION, ACTION_DIM))
    ids = torch.stack(drawn)
    assert not bool((ids[:, :3] == IDM).any())
    assert bool((ids[:, 3:] == IDM).any())


def test_action_loss_types_need_point_mass():
    arch = _arch()
    inputs = _masked_inputs(arch)
    inputs["timestep_sampling"] = {"mode": "full"}
    with pytest.raises(ValueError, match="action_loss_types"):
        arch.compute_loss(**inputs, actions=torch.randn(B, T_ACTION, ACTION_DIM))


def test_prepare_inputs_fills_missing_type_masks_with_all_types():
    from tests.test_prepare_inputs_proprio_mask import _make_sample, _StubArch

    arch = _StubArch()
    a, b = _make_sample(), _make_sample()
    a["action_type_mask"] = DEPLOY_ONLY.clone()
    inputs = arch.prepare_inputs([a, b])
    assert inputs["action_type_mask"].tolist() == [[True, False, False], [True, True, True]]
    assert "action_type_mask" not in arch.prepare_inputs([_make_sample(), _make_sample()])
    if torch.cuda.is_available():  # accelerate hands the batch over already on the GPU
        a["action_type_mask"] = DEPLOY_ONLY.clone().cuda()
        inputs = arch.prepare_inputs([a, _make_sample()])
        assert inputs["action_type_mask"].cpu().tolist() == [[True, False, False], [True, True, True]]
