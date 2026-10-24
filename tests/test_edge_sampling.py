"""Edge timestep sampling (training) and edge denoise schedules (deploy)."""

import pytest
import torch


# ---------------------------------------------------------------------------
# training-side sampler
# ---------------------------------------------------------------------------


def test_normalize_timestep_sampling_defaults():
    from openwam.model.architectures.edge_sampling import EDGES, normalize_timestep_sampling

    assert normalize_timestep_sampling(None) == {"mode": "full"}
    assert normalize_timestep_sampling({"mode": "full", "edge_probs": {"diag": 1}}) == {"mode": "full"}
    out = normalize_timestep_sampling({"mode": "edges"})
    assert out["mode"] == "edges"
    assert set(out["edge_probs"]) == set(EDGES)
    assert abs(sum(out["edge_probs"].values()) - 1.0) < 1e-9
    out = normalize_timestep_sampling({"mode": "edges", "edge_probs": {"diag": 3, "vla": 1}})
    assert out["edge_probs"]["diag"] == pytest.approx(0.75)
    assert out["edge_probs"]["vla"] == pytest.approx(0.25)
    assert out["edge_probs"]["idm"] == 0.0


@pytest.mark.parametrize(
    "cfg",
    [
        {"mode": "corners"},
        {"mode": "edges", "edge_probs": {"nope": 1.0}},
        {"mode": "edges", "edge_probs": {"diag": -1.0}},
    ],
)
def test_normalize_timestep_sampling_rejects(cfg):
    from openwam.model.architectures.edge_sampling import normalize_timestep_sampling

    with pytest.raises(ValueError):
        normalize_timestep_sampling(cfg)


def test_sample_edge_timesteps_geometry():
    from openwam.model.architectures.edge_sampling import EDGES, sample_edge_timesteps

    torch.manual_seed(0)
    n = 1000
    probs = {e: 0.2 for e in EDGES}
    es = sample_edge_timesteps(4096, num_video_timesteps=n, num_action_timesteps=n, edge_probs=probs)
    edge_names = [EDGES[i] for i in es.edge.tolist()]
    for i, name in enumerate(edge_names):
        v, a = int(es.video_ids[i]), int(es.action_ids[i])
        if name == "diag":
            assert v == a and not es.video_clean[i] and not es.action_clean[i]
        elif name == "vla":
            assert v == 0 and not es.video_clean[i] and not es.action_clean[i]
        elif name == "idm":
            assert es.video_clean[i] and not es.action_clean[i]
        elif name == "vp":
            assert a == 0 and not es.video_clean[i] and not es.action_clean[i]
        elif name == "fdm":
            assert es.action_clean[i] and not es.video_clean[i]
    fracs = es.edge_fractions()
    for name in EDGES:
        assert abs(fracs[f"edge_frac_{name}"] - 0.2) < 0.03
    assert int(es.video_ids.max()) < n and int(es.action_ids.max()) < n


def test_sample_edge_timesteps_forces_vp_without_actions():
    from openwam.model.architectures.edge_sampling import EDGES, sample_edge_timesteps

    torch.manual_seed(1)
    has_action = torch.tensor([True, False, False, True])
    es = sample_edge_timesteps(
        4, num_video_timesteps=1000, num_action_timesteps=1000, edge_probs={"diag": 1.0}, has_action=has_action
    )
    assert [EDGES[i] for i in es.edge.tolist()] == ["diag", "vp", "vp", "diag"]
    assert es.action_ids[1] == 0 and es.action_ids[2] == 0


def test_sample_edge_timesteps_respects_boundary_and_seed():
    from openwam.model.architectures.edge_sampling import sample_edge_timesteps

    probs = {"diag": 1.0}
    torch.manual_seed(7)
    a = sample_edge_timesteps(64, num_video_timesteps=1000, num_action_timesteps=1000, edge_probs=probs, min_id=100, max_id=200)
    torch.manual_seed(7)
    b = sample_edge_timesteps(64, num_video_timesteps=1000, num_action_timesteps=1000, edge_probs=probs, min_id=100, max_id=200)
    assert torch.equal(a.video_ids, b.video_ids) and torch.equal(a.edge, b.edge)
    assert int(a.video_ids.min()) >= 100 and int(a.video_ids.max()) < 200


# ---------------------------------------------------------------------------
# compute_loss integration on the tiny mock architecture
# ---------------------------------------------------------------------------


def _tiny_arch_and_inputs():
    from tests.test_openwam_trainer import _make_fake_loss_inputs, _make_tiny_arch

    arch = _make_tiny_arch()
    arch.init_training_schedulers(1000)
    B, T_action, action_dim = 6, 5, 7
    inputs = _make_fake_loss_inputs(B=B, action_dim=action_dim, T_action=T_action, video_dim=64)
    actions = torch.randn(B, T_action, action_dim)
    return arch, inputs, actions


def test_compute_loss_full_mode_is_unchanged_by_config_key():
    arch, inputs, actions = _tiny_arch_and_inputs()
    torch.manual_seed(3)
    ref = arch.compute_loss(**dict(inputs), actions=actions.clone())
    torch.manual_seed(3)
    out = arch.compute_loss(**dict(inputs), timestep_sampling={"mode": "full"}, actions=actions.clone())
    assert torch.allclose(ref["loss"], out["loss"])
    assert "extra" not in out


def test_compute_loss_edges_mode_runs_and_reports_fractions():
    from openwam.model.architectures.edge_sampling import normalize_timestep_sampling

    arch, inputs, actions = _tiny_arch_and_inputs()
    ts = normalize_timestep_sampling({"mode": "edges"})
    torch.manual_seed(5)
    out = arch.compute_loss(**dict(inputs), timestep_sampling=ts, actions=actions)
    assert torch.isfinite(out["loss"])
    fr = out["extra"]
    assert set(fr) == {f"edge_frac_{e}" for e in ("diag", "vla", "idm", "vp", "fdm")}
    assert abs(sum(fr.values()) - 1.0) < 1e-6


def test_compute_loss_clean_action_edge_drops_action_loss():
    """fdm only: actions are clean conditioning, so the action term must vanish."""
    from openwam.model.architectures.edge_sampling import normalize_timestep_sampling

    arch, inputs, actions = _tiny_arch_and_inputs()
    ts = normalize_timestep_sampling({"mode": "edges", "edge_probs": {"fdm": 1.0}})
    out = arch.compute_loss(**dict(inputs), timestep_sampling=ts, actions=actions)
    assert out["loss_action"].item() == 0.0
    assert out["loss_video"].item() > 0.0


def test_compute_loss_clean_video_edge_drops_video_loss():
    """idm only: video is clean conditioning, so the video term must vanish."""
    from openwam.model.architectures.edge_sampling import normalize_timestep_sampling

    arch, inputs, actions = _tiny_arch_and_inputs()
    ts = normalize_timestep_sampling({"mode": "edges", "edge_probs": {"idm": 1.0}})
    out = arch.compute_loss(**dict(inputs), timestep_sampling=ts, actions=actions)
    assert out["loss_video"].item() == 0.0
    assert out["loss_action"].item() > 0.0


def test_compute_loss_edges_mode_action_less_batch_falls_back():
    """No actions supervised -> edge sampling is inert (plain video loss)."""
    from openwam.model.architectures.edge_sampling import normalize_timestep_sampling

    arch, inputs, _ = _tiny_arch_and_inputs()
    ts = normalize_timestep_sampling({"mode": "edges"})
    out = arch.compute_loss(**dict(inputs), timestep_sampling=ts, actions=None, lambda_action=0.0)
    assert torch.isfinite(out["loss"]) and "extra" not in out


def test_set_training_runtime_threads_timestep_sampling_into_prepare_inputs():
    from tests.test_openwam_trainer import _make_tiny_arch

    arch = _make_tiny_arch()
    arch.set_training_runtime(timestep_sampling={"mode": "edges", "edge_probs": {"diag": 1}})
    assert arch._timestep_sampling["mode"] == "edges"
    assert arch._timestep_sampling["edge_probs"]["diag"] == 1.0
    arch.set_training_runtime()
    assert arch._timestep_sampling == {"mode": "full"}


# ---------------------------------------------------------------------------
# deploy-side edge schedules
# ---------------------------------------------------------------------------


def _two_schedulers():
    from openwam.model.action_backbone.scheduler import ActionScheduler
    from openwam.model.video_backbone.wan.shared.diffusion import FlowMatchScheduler

    return FlowMatchScheduler("Wan"), ActionScheduler()


def test_schedule_vla_pins_video_at_noise():
    from openwam.deploy.denoise_schedule import make_schedule, schedule_sync

    v, a = _two_schedulers()
    sync = make_schedule("sync", v, a, num_steps=10, shift=5.0)
    vla = make_schedule("vla", v, a, num_steps=10, shift=5.0)
    assert len(vla) == len(sync) == 11
    assert all(tv == 1000.0 for tv, _ in vla)  # video never steps
    assert [ta for _, ta in vla] == [ta for _, ta in sync]  # action grid identical to sync
    assert vla[-1] == (1000.0, 0.0)
    assert schedule_sync(v, a, num_steps=10, shift=5.0) == sync


def test_schedule_idm_is_vp_then_inverse_dynamics():
    from openwam.deploy.denoise_schedule import make_schedule

    v, a = _two_schedulers()
    sync = make_schedule("sync", v, a, num_steps=10, shift=5.0)
    idm = make_schedule("idm", v, a, num_steps=10, shift=5.0)
    assert len(idm) == 2 * 10 + 1
    stage1, stage2 = idm[:10], idm[10:20]
    assert [tv for tv, _ in stage1] == [tv for tv, _ in sync[:10]]
    assert all(ta == 1000.0 for _, ta in stage1)  # action at pure noise while the video denoises
    assert all(tv == 0.0 for tv, _ in stage2)  # video clean while the action denoises
    assert [ta for _, ta in stage2] == [ta for _, ta in sync[:10]]
    assert idm[-1] == (0.0, 0.0)


def test_schedule_vp_pins_action_at_noise():
    from openwam.deploy.denoise_schedule import make_schedule

    v, a = _two_schedulers()
    vp = make_schedule("vp", v, a, num_steps=10, shift=5.0)
    assert all(ta == 1000.0 for _, ta in vp)
    assert vp[-1] == (0.0, 1000.0)


def test_edge_modes_reject_async_controls():
    from openwam.deploy.denoise_schedule import normalize_denoise_config

    for mode in ("vla", "idm", "vp"):
        cfg = normalize_denoise_config({"denoise_mode": mode})
        assert cfg.denoise_mode == mode
        with pytest.raises(ValueError, match="denoise_mode='async'"):
            normalize_denoise_config({"denoise_mode": mode, "variance_shift_alpha": 4.0})
        # per-request path resets the inactive knobs instead of raising
        assert normalize_denoise_config({"denoise_mode": mode, "linear_offset": 0.4}, reset_inactive=True).denoise_mode == mode


def test_schedule_idm_clean_video_timestep_is_configurable():
    """Stage 2 can report the video at the model's smallest TRAINING timestep.

    Pinning at exactly 0 is truthful and matches the `idm` training edge, but a
    checkpoint trained only on independently drawn timesteps never saw 0, so the
    knob keeps that baseline inside its own support without changing the latents.
    """
    from openwam.deploy.denoise_schedule import make_schedule, smallest_training_timestep

    v, a = _two_schedulers()
    default = make_schedule("idm", v, a, num_steps=10, shift=5.0)
    assert all(tv == 0.0 for tv, _ in default[10:20])

    t_min = smallest_training_timestep(v, num_train_steps=1000, shift=5.0)
    assert 4.0 < t_min < 6.0, t_min  # Wan grid at shift 5
    shifted = make_schedule("idm", v, a, num_steps=10, shift=5.0, clean_video_timestep=t_min)
    assert all(tv == t_min for tv, _ in shifted[10:20])
    assert shifted[:10] == default[:10] and shifted[-1] == (0.0, 0.0)
    # the action series is untouched
    assert [ta for _, ta in shifted[10:20]] == [ta for _, ta in default[10:20]]


def test_clean_video_timestep_ignored_by_non_idm_modes():
    from openwam.deploy.denoise_schedule import make_schedule

    v, a = _two_schedulers()
    for mode in ("sync", "vla", "vp"):
        assert make_schedule(mode, v, a, num_steps=8, shift=5.0, clean_video_timestep=5.0) == make_schedule(
            mode, v, a, num_steps=8, shift=5.0
        )
