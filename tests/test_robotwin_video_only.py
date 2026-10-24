"""RoboTwin unlabeled demonstrations: drop_actions / drop_proprio / tau_types / action_loss_types."""

import os
import tempfile

import numpy as np
import pytest
import torch

from tests.test_robotwin_dataloader import _create_mock_episode, _create_normalization_stats


def _layout(root, tasks=("task_a", "task_b"), variants=("clean_50", "randomized_500"), n_eps=2):
    for task in tasks:
        for variant in variants:
            data_dir = os.path.join(root, task, f"test-robot_{variant}", "data")
            os.makedirs(data_dir)
            for i in range(n_eps):
                _create_mock_episode(os.path.join(data_dir, f"episode{i}.hdf5"), T=12, seed=i + 7 * len(variant))
    stats = os.path.join(root, "stats.npy")
    _create_normalization_stats(stats)
    return stats


def _multi(root, stats, variant, **kw):
    from openwam.dataloader.robotwin import MultiTaskRoboTwinDataset

    return MultiTaskRoboTwinDataset(
        dataset_dir=root,
        embodiment="test-robot",
        variant=variant,
        normalization_stats_path=stats,
        num_frames=5,
        height=32,
        width=32,
        action_mode="eef",
        video_stride=2,
        multiview=False,
        unify_action=True,
        unify_action_map=["0-9", "34-43"],
        **kw,
    )


def test_drop_actions_withholds_actions_and_proprio():
    with tempfile.TemporaryDirectory() as root:
        stats = _layout(root)
        lab = _multi(root, stats, "clean_50", tau_types={"deploy": 0.45, "idm": 0.15, "interior": 0.40})
        unl = _multi(root, stats, "randomized_500", drop_actions=True, drop_proprio=True,
                     tau_types={"deploy": 0.75, "idm": 0.0, "interior": 0.25})
        a, b = lab[0], unl[0]
        # labeled: real targets in the unified slots 0-9 and 34-43
        assert a["action_mask"].any() and a["proprio_mask"].any()
        assert a["action_mask"][:, :10].all() and a["action_mask"][:, 34:44].all() and not a["action_mask"][:, 10:34].any()
        np.testing.assert_allclose(a["tau_type_probs"].numpy(), [0.45, 0.15, 0.40], atol=1e-6)
        # unlabeled: no target, no state, same video
        assert not b["action_mask"].any() and not b["proprio_mask"].any()
        assert float(b["action"].abs().sum()) == 0.0 and float(b["proprio"].abs().sum()) == 0.0
        np.testing.assert_allclose(b["tau_type_probs"].numpy(), [0.75, 0.0, 0.25], atol=1e-6)
        assert len(b["video"]) == len(a["video"]) == 3
        assert "action_type_mask" not in a and "action_type_mask" not in b


def test_drop_proprio_only_keeps_actions():
    with tempfile.TemporaryDirectory() as root:
        stats = _layout(root)
        ds = _multi(root, stats, "clean_50", drop_proprio=True)
        s = ds[3]
        assert s["action_mask"].any() and not s["proprio_mask"].any()
        assert "tau_type_probs" not in s


def test_action_loss_types_and_validation():
    with tempfile.TemporaryDirectory() as root:
        stats = _layout(root)
        ds = _multi(root, stats, "clean_50", tau_types={"deploy": 0.75, "interior": 0.25}, action_loss_types=["deploy"])
        assert ds[0]["action_type_mask"].tolist() == [True, False, False]
        with pytest.raises(ValueError):  # action-free source with labels to score
            _multi(root, stats, "clean_50", drop_actions=True, tau_types={"deploy": 1.0}, action_loss_types=["deploy"])
        with pytest.raises(ValueError):  # action-free source restricted to the idm type
            _multi(root, stats, "clean_50", drop_actions=True, tau_types={"idm": 1.0})
        with pytest.raises(ValueError):  # action_loss_types without tau_types
            _multi(root, stats, "clean_50", action_loss_types=["deploy"])


def test_mixture_from_config_and_collate():
    """The robotwin_cotrain mixture builds through the registry and its batches reach prepare_inputs."""
    from omegaconf import OmegaConf

    from openwam.dataloader.registry import build_dataset

    with tempfile.TemporaryDirectory() as root:
        stats = _layout(root)
        src = dict(type="robotwin", dataset_dir=root, embodiment="test-robot", action_mode="eef", num_frames=5,
                   video_stride=2, height=32, width=32, multiview=False, unify_action=True,
                   unify_action_map=["0-9", "34-43"], normalization_stats_path=stats, normalize_mode="min-max")
        cfg = OmegaConf.create({
            "type": "mixture", "weight_strategy": "manual", "batch_composition": {"labeled": 2, "unlabeled": 2},
            "datasets": {
                "labeled": {**src, "enabled": True, "weight": 1.0, "variant": "clean_50",
                            "tau_types": {"deploy": 0.45, "idm": 0.15, "interior": 0.40}},
                "unlabeled": {**src, "enabled": True, "weight": 1.0, "variant": "randomized_500",
                              "drop_actions": True, "drop_proprio": True,
                              "tau_types": {"deploy": 0.75, "idm": 0.0, "interior": 0.25}},
            },
        })
        mix = build_dataset(cfg)
        assert mix.normalization_stats_path == stats
        n_unl = n_lab = 0
        for i in range(len(mix)):
            s = mix[i]
            if s["action_mask"].any():
                n_lab += 1
                assert torch.allclose(s["tau_type_probs"], torch.tensor([0.45, 0.15, 0.40]))
            else:
                n_unl += 1
                assert not s["proprio_mask"].any()
                assert torch.allclose(s["tau_type_probs"], torch.tensor([0.75, 0.0, 0.25]))
        assert n_lab > 0 and n_unl > 0


def test_episode_length_cache_roundtrip():
    """The first construction writes the length cache; the second reads it and agrees."""
    from openwam.dataloader.robotwin import _LENGTH_CACHE_NAME, RoboTwinDataset

    with tempfile.TemporaryDirectory() as root:
        for i in range(3):
            _create_mock_episode(os.path.join(root, f"episode{i}.hdf5"), T=10 + i, seed=i)
        kw = dict(data_root=root, num_frames=5, height=32, width=32, action_mode="eef", video_stride=1, normalize_mode=None)
        a = RoboTwinDataset(**kw)
        assert os.path.exists(os.path.join(root, _LENGTH_CACHE_NAME))
        b = RoboTwinDataset(**kw)
        assert a._episode_lengths == b._episode_lengths == [10, 11, 12]
        assert len(a) == len(b) and b.action_dim == 20
        # a changed episode list invalidates the cache
        _create_mock_episode(os.path.join(root, "episode3.hdf5"), T=7, seed=3)
        c = RoboTwinDataset(**kw)
        assert c._episode_lengths == [10, 11, 12, 7]


def test_episode_range_splits_one_task_without_touching_the_cache():
    """episode_range keeps episode<N> with start <= N < stop; the length cache keeps describing every episode."""
    from openwam.dataloader.robotwin import _LENGTH_CACHE_NAME, RoboTwinDataset

    with tempfile.TemporaryDirectory() as root:
        for i in range(12):
            _create_mock_episode(os.path.join(root, f"episode{i}.hdf5"), T=10 + i, seed=i)
        kw = dict(data_root=root, num_frames=5, height=32, width=32, action_mode="eef", video_stride=1, normalize_mode=None)
        full = RoboTwinDataset(**kw)
        cache = os.path.join(root, _LENGTH_CACHE_NAME)
        mtime = os.path.getmtime(cache)
        a = RoboTwinDataset(**kw, episode_range=[0, 3])
        b = RoboTwinDataset(**kw, episode_range=[3, 500])
        num = lambda ds: sorted(int(os.path.basename(p)[len("episode"):-len(".hdf5")]) for p in ds._episode_files)
        assert num(a) == [0, 1, 2] and num(b) == list(range(3, 12))
        assert sorted(a._episode_lengths) == [10, 11, 12]
        assert len(a) + len(b) == len(full)
        assert os.path.getmtime(cache) == mtime
        assert sorted(RoboTwinDataset(**kw)._episode_lengths) == sorted(full._episode_lengths)
        with pytest.raises(ValueError):
            RoboTwinDataset(**kw, episode_range=[50, 60])


def test_mixture_with_episode_ranges_splits_labeled_and_video_only():
    """One variant split by episode_range into a labeled and a video-only source, next to a labeled source."""
    from omegaconf import OmegaConf

    from openwam.dataloader.registry import build_dataset

    with tempfile.TemporaryDirectory() as root:
        stats = _layout(root, n_eps=4)
        src = dict(type="robotwin", dataset_dir=root, embodiment="test-robot", action_mode="eef", num_frames=5,
                   video_stride=2, height=32, width=32, multiview=False, unify_action=True,
                   unify_action_map=["0-9", "34-43"], normalization_stats_path=stats, normalize_mode="min-max")
        lab_tau = {"deploy": 0.45, "idm": 0.15, "interior": 0.40}
        cfg = OmegaConf.create({
            "type": "mixture", "weight_strategy": "manual",
            "batch_composition": {"labeled": 1, "labeled_rand": 1, "unlabeled": 2},
            "datasets": {
                "labeled": {**src, "enabled": True, "weight": 1.0, "variant": "clean_50", "tau_types": lab_tau},
                "labeled_rand": {**src, "enabled": True, "weight": 1.0, "variant": "randomized_500",
                                 "episode_range": [0, 1], "tau_types": lab_tau},
                "unlabeled": {**src, "enabled": True, "weight": 1.0, "variant": "randomized_500",
                              "episode_range": [1, 4], "drop_actions": True, "drop_proprio": True,
                              "tau_types": {"deploy": 0.75, "idm": 0.0, "interior": 0.25}},
            },
        })
        mix = build_dataset(cfg)
        sizes = {name: len(ds) for name, ds in zip(cfg.datasets.keys(), mix.datasets)} if hasattr(mix, "datasets") else None
        if sizes:
            assert sizes["labeled_rand"] * 3 == sizes["unlabeled"]   # equal-length mock episodes: 1 vs 3 per task
        n_unl = n_lab = 0
        for i in range(len(mix)):
            s = mix[i]
            if s["action_mask"].any():
                n_lab += 1
            else:
                n_unl += 1
                assert torch.allclose(s["tau_type_probs"], torch.tensor([0.75, 0.0, 0.25]))
        assert n_lab > 0 and n_unl > 0
