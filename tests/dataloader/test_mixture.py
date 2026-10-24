"""Tests for openwam/dataloader/mixture.py — MixtureDataset.

Uses FakeActionDataset (from conftest.FakeActionDataset) so no parquet/mp4
fixtures are needed; the tests target dispatch logic, weight strategies,
strict_action_dim, set_epoch, and the _dataset_name / get_dataset API.
"""

from __future__ import annotations

import numpy as np
import pytest

from openwam.dataloader.mixture import MixtureDataset

# ---------------------------------------------------------------------------
# Construction + basic invariants
# ---------------------------------------------------------------------------


class TestMixtureConstruction:
    def test_empty_buckets_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            MixtureDataset([])

    def test_all_zero_manual_weights_raises(self, fake_dataset_factory):
        # Regression (M2): all-zero weights must raise a clear error instead of
        # a bare ZeroDivisionError from the weight normalization.
        a = fake_dataset_factory(10)
        b = fake_dataset_factory(15)
        with pytest.raises(ValueError, match="zero-weight"):
            MixtureDataset([a, b], weights=[0.0, 0.0])

    def test_negative_weight_raises(self, fake_dataset_factory):
        # Regression (M2): a negative weight must be rejected explicitly rather
        # than silently treated as a zero-weight skip in _build_index_map.
        a = fake_dataset_factory(10)
        b = fake_dataset_factory(15)
        with pytest.raises(ValueError, match="negative"):
            MixtureDataset([a, b], weights=[-1.0, 2.0])

    def test_length_is_sum_of_virtual_n(self, fake_dataset_factory):
        a = fake_dataset_factory(10)
        b = fake_dataset_factory(15)
        m = MixtureDataset([a, b], weights=[1.0, 1.0])
        # With uniform weights both sources get round(total_real * 0.5) = 12.
        # 12 + 12 = 24; close to total_real but rounding may bias by 1.
        total_real = len(a) + len(b)
        assert abs(len(m) - total_real) <= 1

    def test_default_weights_proportional_full_coverage(self, fake_dataset_factory):
        a = fake_dataset_factory(10)
        b = fake_dataset_factory(15)
        m = MixtureDataset([a, b], weights=None)
        # weights=None uses [len(a), len(b)] → proportional → virtual_n_i = N_i.
        assert len(m) == len(a) + len(b)

        # Every (di, si) pair appears at least once.
        seen = set()
        for k in range(len(m)):
            di, si = m._index_map[k]
            seen.add((int(di), int(si)))
        expected = {(0, i) for i in range(len(a))} | {(1, i) for i in range(len(b))}
        assert seen == expected

    def test_names_default_to_source_i(self, fake_dataset_factory):
        m = MixtureDataset([fake_dataset_factory(5), fake_dataset_factory(7)], weights=[1.0, 1.0])
        assert m.names == ["source_0", "source_1"]

    def test_named_buckets(self, fake_dataset_factory):
        m = MixtureDataset(
            [fake_dataset_factory(5), fake_dataset_factory(7)],
            weights=[1.0, 1.0],
            names=["alpha", "beta"],
        )
        assert m.names == ["alpha", "beta"]

    def test_names_length_mismatch_raises(self, fake_dataset_factory):
        with pytest.raises(ValueError, match="names length"):
            MixtureDataset(
                [fake_dataset_factory(5), fake_dataset_factory(7)],
                weights=[1.0, 1.0],
                names=["only-one"],
            )


# ---------------------------------------------------------------------------
# Strict action_dim
# ---------------------------------------------------------------------------


class TestStrictActionDim:
    def test_strict_mismatch_raises(self, fake_dataset_factory):
        a = fake_dataset_factory(5, action_dim=20)
        b = fake_dataset_factory(7, action_dim=24)
        with pytest.raises(ValueError, match="same action_dim"):
            MixtureDataset([a, b], weights=[1.0, 1.0], strict_action_dim=True)

    def test_strict_match_ok(self, fake_dataset_factory):
        a = fake_dataset_factory(5, action_dim=20)
        b = fake_dataset_factory(7, action_dim=20)
        m = MixtureDataset([a, b], weights=[1.0, 1.0], strict_action_dim=True)
        assert m.action_dim == 20

    def test_legacy_pad_to_max(self, fake_dataset_factory):
        # strict=False, dims differ → max dim wins.
        a = fake_dataset_factory(5, action_dim=14)
        b = fake_dataset_factory(7, action_dim=20)
        m = MixtureDataset([a, b], weights=[1.0, 1.0], strict_action_dim=False)
        assert m.action_dim == 20

    def test_normalization_stats_always_none(self, fake_dataset_factory):
        # Even if sub-buckets carry a stats dict, mixture must NOT aggregate.
        a = fake_dataset_factory(5, normalization_stats={"mean": np.zeros(20), "std": np.ones(20)})
        b = fake_dataset_factory(7, normalization_stats={"mean": np.ones(20), "std": np.ones(20) * 2})
        m = MixtureDataset([a, b], weights=[1.0, 1.0])
        assert m.normalization_stats is None


# ---------------------------------------------------------------------------
# Dispatch + name propagation
# ---------------------------------------------------------------------------


class TestDispatch:
    def test_sample_carries_dataset_index_and_name(self, fake_dataset_factory):
        a = fake_dataset_factory(5)
        b = fake_dataset_factory(7)
        m = MixtureDataset([a, b], weights=[1.0, 1.0], names=["alpha", "beta"])
        s = m[0]
        assert s["_dataset_index"] in (0, 1)
        assert s["_dataset_name"] in ("alpha", "beta")
        # Name and index agree.
        assert s["_dataset_name"] == m.names[s["_dataset_index"]]

    def test_get_dataset_by_name(self, fake_dataset_factory):
        a = fake_dataset_factory(5)
        b = fake_dataset_factory(7)
        m = MixtureDataset([a, b], weights=[1.0, 1.0], names=["alpha", "beta"])
        assert m.get_dataset("alpha") is a
        assert m.get_dataset("beta") is b

    def test_get_dataset_unknown_name_raises_keyerror(self, fake_dataset_factory):
        m = MixtureDataset(
            [fake_dataset_factory(5), fake_dataset_factory(7)],
            weights=[1.0, 1.0],
            names=["alpha", "beta"],
        )
        with pytest.raises(KeyError, match="no sub-dataset named 'gamma'"):
            m.get_dataset("gamma")

    def test_dataset_sample_counts_by_name(self, fake_dataset_factory):
        a = fake_dataset_factory(10)
        b = fake_dataset_factory(20)
        m = MixtureDataset([a, b], weights=None, names=["alpha", "beta"])  # proportional
        counts = m.dataset_sample_counts()
        # Exact counts under proportional weights.
        assert counts == {"alpha": 10, "beta": 20}


# ---------------------------------------------------------------------------
# set_epoch
# ---------------------------------------------------------------------------


class TestSetEpoch:
    def test_set_epoch_changes_order(self, fake_dataset_factory):
        a = fake_dataset_factory(50)
        b = fake_dataset_factory(50)
        m = MixtureDataset([a, b], weights=None, seed=42, names=["a", "b"])  # proportional
        order_0 = m._index_map.copy()
        m.set_epoch(1)
        order_1 = m._index_map.copy()
        # Same total length, different sample ordering.
        assert len(order_0) == len(order_1)
        assert not (order_0 == order_1).all()

    def test_set_epoch_preserves_coverage_under_proportional(self, fake_dataset_factory):
        a = fake_dataset_factory(50)
        b = fake_dataset_factory(70)
        m = MixtureDataset([a, b], weights=None, seed=42)  # proportional
        # Coverage at epoch 0
        seen_0 = {(int(d), int(s)) for d, s in m._index_map}
        m.set_epoch(5)
        seen_5 = {(int(d), int(s)) for d, s in m._index_map}
        # Both epochs cover the full union.
        full = {(0, i) for i in range(50)} | {(1, i) for i in range(70)}
        assert seen_0 == full
        assert seen_5 == full

    def test_set_epoch_idempotent_with_same_arg(self, fake_dataset_factory):
        a = fake_dataset_factory(30)
        m = MixtureDataset([a], weights=None, seed=42)
        initial_map = m._index_map
        m.set_epoch(0)
        assert m._index_map is initial_map

        m.set_epoch(3)
        epoch_3_map = m._index_map
        m.set_epoch(3)
        assert m._index_map is epoch_3_map


# ---------------------------------------------------------------------------
# Partial cycles (virtual_n not a multiple of the source size)
# ---------------------------------------------------------------------------


def _visits(m, di, n):
    """Per-real-index visit counts of source ``di`` in the current index map."""
    si = m._index_map[m._index_map[:, 0] == di, 1]
    return np.bincount(si, minlength=n)


class TestPartialCycle:
    """Regression: ``arange(virtual_n) % n_real`` kept a FIXED prefix of every
    truncated source (and gave an upsampled source's extra visits to its lowest
    indices), and set_epoch only reordered that same prefix. Readers order their
    indices by episode, so a whole block of episodes was never trained on."""

    def test_truncated_source_is_a_random_subset_not_a_prefix(self, fake_dataset_factory):
        # 100 + 400 real samples at equal weight: 250 virtual samples each.
        m = MixtureDataset([fake_dataset_factory(100), fake_dataset_factory(400)], weights=[1.0, 1.0], seed=0)
        big = _visits(m, 1, 400)
        assert big.sum() == 250
        assert big.max() == 1  # a truncated source never repeats an index within an epoch
        assert (big[250:] > 0).any()  # the prefix bug kept exactly indices 0..249

    def test_upsampled_source_extra_visits_are_random(self, fake_dataset_factory):
        m = MixtureDataset([fake_dataset_factory(100), fake_dataset_factory(400)], weights=[1.0, 1.0], seed=0)
        small = _visits(m, 0, 100)
        # 250 = 2 full cycles + 50 extra visits.
        assert set(np.unique(small).tolist()) == {2, 3}
        assert int((small == 3).sum()) == 50
        assert not (small[:50] == 3).all()  # the prefix bug gave the extras to indices 0..49

    def test_set_epoch_redraws_the_subset_and_eventually_covers_the_source(self, fake_dataset_factory):
        m = MixtureDataset([fake_dataset_factory(100), fake_dataset_factory(400)], weights=[1.0, 1.0], seed=0)
        subsets, seen = [], set()
        for epoch in range(12):
            m.set_epoch(epoch)
            drawn = frozenset(np.flatnonzero(_visits(m, 1, 400)).tolist())
            assert len(drawn) == 250
            subsets.append(drawn)
            seen |= drawn
        assert len(set(subsets)) == len(subsets)  # a fresh subset every epoch
        assert seen == set(range(400))

    def test_exact_cycles_keep_the_previous_index_map(self, fake_dataset_factory):
        # virtual_n == n_real for every source (proportional weights): the map
        # must be byte-identical to the pre-fix construction, so runs that never
        # truncated (single source, proportional, equal sizes) are unaffected.
        m = MixtureDataset([fake_dataset_factory(37), fake_dataset_factory(81)], weights=None, seed=123)
        combined = np.concatenate(
            [
                np.stack([np.full(37, 0), np.arange(37)], axis=1),
                np.stack([np.full(81, 1), np.arange(81)], axis=1),
            ]
        ).astype(np.int32)
        expected = combined[np.random.RandomState(123).permutation(len(combined))]
        np.testing.assert_array_equal(m._index_map, expected)

    def test_equal_sized_sources_are_unchanged_under_manual_weights(self, fake_dataset_factory):
        m = MixtureDataset([fake_dataset_factory(64), fake_dataset_factory(64)], weights=[1.0, 1.0], seed=7)
        for di in (0, 1):
            assert (_visits(m, di, 64) == 1).all()

    def test_same_seed_same_map(self, fake_dataset_factory):
        build = lambda: MixtureDataset(  # noqa: E731
            [fake_dataset_factory(100), fake_dataset_factory(400)], weights=[1.0, 1.0], seed=5
        )
        np.testing.assert_array_equal(build()._index_map, build()._index_map)


class TestNormalizationStatsPath:
    """The mixture forwards ONE stats file to the checkpoint, or none when ambiguous."""

    def _pair(self, fake_dataset_factory, tmp_path, a_bytes, b_bytes):
        pa, pb = tmp_path / "a.npy", tmp_path / "b.npy"
        pa.write_bytes(a_bytes)
        pb.write_bytes(b_bytes)
        a, b = fake_dataset_factory(5), fake_dataset_factory(7)
        a.normalization_stats_path, b.normalization_stats_path = str(pa), str(pb)
        return MixtureDataset([a, b], weights=[1.0, 1.0]), pa, pb

    def test_identical_files_at_different_paths_are_one_action_space(self, fake_dataset_factory, tmp_path):
        m, pa, pb = self._pair(fake_dataset_factory, tmp_path, b"same", b"same")
        assert m.normalization_stats_path == sorted([str(pa), str(pb)])[0]

    def test_different_files_stay_ambiguous(self, fake_dataset_factory, tmp_path):
        m, _, _ = self._pair(fake_dataset_factory, tmp_path, b"one", b"two")
        assert m.normalization_stats_path is None


class TestBatchComposition:
    """``batch_composition``: every block of consecutive indices has a fixed per-source count."""

    def _mix(self, fake_dataset_factory, sizes=(40, 300), comp=None, seed=3):
        comp = comp or {"labeled": 4, "unlabeled": 4}
        return MixtureDataset(
            [fake_dataset_factory(n) for n in sizes], weights=[1.0, 1.0], seed=seed,
            names=["labeled", "unlabeled"], batch_composition=comp,
        )

    def test_every_block_has_the_exact_composition(self, fake_dataset_factory):
        m = self._mix(fake_dataset_factory)
        assert m.batch_block_size == 8 and len(m) % 8 == 0
        blocks = m._index_map.reshape(-1, 8, 2)
        assert ((blocks[:, :, 0] == 0).sum(axis=1) == 4).all()
        assert ((blocks[:, :, 0] == 1).sum(axis=1) == 4).all()
        # the slots are shuffled inside a block, not always labelled-first
        assert not (blocks[:, :4, 0] == 0).all()

    def test_each_source_is_covered_and_the_big_one_exactly_once(self, fake_dataset_factory):
        m = self._mix(fake_dataset_factory, sizes=(40, 300))
        idx = m._index_map
        big = np.bincount(idx[idx[:, 0] == 1, 1], minlength=300)
        small = np.bincount(idx[idx[:, 0] == 0, 1], minlength=40)
        assert len(m) == 300 // 4 * 8 and (big == 1).all()  # 75 blocks: the 300 clips once each
        assert small.min() >= 7 and small.max() <= 8  # 300 slots over 40 demos: back-to-back permutations

    def test_set_epoch_redraws_and_keeps_the_composition(self, fake_dataset_factory):
        m = self._mix(fake_dataset_factory)
        before = m._index_map.copy()
        m.set_epoch(1)
        assert not np.array_equal(before, m._index_map)
        assert ((m._index_map.reshape(-1, 8, 2)[:, :, 0] == 0).sum(axis=1) == 4).all()

    def test_bad_compositions_are_refused(self, fake_dataset_factory):
        with pytest.raises(ValueError, match="not enabled"):
            self._mix(fake_dataset_factory, comp={"labelled": 4, "unlabeled": 4})
        with pytest.raises(ValueError, match="positive total"):
            self._mix(fake_dataset_factory, comp={"labeled": 0, "unlabeled": 0})

    def test_single_source_composition(self, fake_dataset_factory):
        m = self._mix(fake_dataset_factory, comp={"labeled": 8})
        assert (m._index_map[:, 0] == 0).all() and len(m) == 40

    def test_accelerate_sharding_keeps_every_rank_batch_composed(self, fake_dataset_factory):
        """Accelerate hands each rank whole batches of consecutive indices (split_batches=False)."""
        import torch
        from accelerate.data_loader import BatchSamplerShard

        m = self._mix(fake_dataset_factory)
        sampler = torch.utils.data.BatchSampler(torch.utils.data.SequentialSampler(m), batch_size=8, drop_last=False)
        for rank in range(4):
            shard = BatchSamplerShard(sampler, num_processes=4, process_index=rank, split_batches=False, even_batches=True)
            n = 0
            for batch in shard:
                src = m._index_map[np.asarray(batch), 0]
                assert len(batch) == 8 and (src == 0).sum() == 4, (rank, batch)
                n += 1
            assert n >= len(m) // 8 // 4

    def test_from_config_reads_the_composition(self, fake_dataset_factory, monkeypatch):
        from omegaconf import OmegaConf

        import openwam.dataloader.registry as registry

        sizes = {"a": 24, "b": 96}
        monkeypatch.setattr(registry, "build_dataset", lambda cfg, split="train": fake_dataset_factory(sizes[cfg["tag"]]))
        cfg = OmegaConf.create({"type": "mixture", "weight_strategy": "manual", "batch_composition": {"a": 2, "b": 6},
                                "datasets": {"a": {"tag": "a", "weight": 1.0}, "b": {"tag": "b", "weight": 1.0}}})
        m = MixtureDataset.from_config(cfg)
        assert m.batch_block_size == 8
        assert ((m._index_map.reshape(-1, 8, 2)[:, :, 0] == 0).sum(axis=1) == 2).all()
