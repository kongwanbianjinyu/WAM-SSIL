"""Joint (t_video, t_action) timestep sampling restricted to the plane's edges.

Upstream OpenWAM draws the two stream timesteps independently, so training
covers the whole ``(sigma_v, sigma_a)`` noise plane (paper Fig. 12c). This
module instead places every sample on one of five 1-D paths through that
plane; each path is exactly one inference regime the model is later asked to
run, so the training distribution is concentrated on the trajectories the
deploy schedules actually trace:

    diag  sigma_v == sigma_a          joint WAM (the ``sync`` schedule's diagonal)
    vla   sigma_v == 1, sigma_a free  action-only policy: video tokens are pure noise
    idm   sigma_v == 0, sigma_a free  inverse dynamics: clean video conditions the actions
    vp    sigma_a == 1, sigma_v free  video prediction: action tokens are pure noise
    fdm   sigma_a == 0, sigma_v free  forward dynamics: clean actions condition the video

Positions along a path are drawn from the schedulers' discrete training grids
(same index on both grids, which is also how ``schedule_sync`` pairs the two
streams at inference), so the marginal noise level per stream matches the
upstream sampler. A stream held at its clean endpoint is conditioning, not a
prediction target: its loss is dropped for that sample (``*_clean`` masks). A
stream held at pure noise keeps its regular loss weight, which the BSMNTW
schedule already sets to zero at sigma == 1.

Samples without any valid action label (``has_action`` False) can only sit on
``vp``; that is how video-only data joins the mixture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import torch

EDGES: tuple[str, ...] = ("diag", "vla", "idm", "vp", "fdm")
_EDGE_INDEX = {name: i for i, name in enumerate(EDGES)}
VALID_MODES: tuple[str, ...] = ("full", "edges", "point_mass")


def normalize_timestep_sampling(cfg=None) -> dict:
    """Validate the ``training.timestep_sampling`` block into a plain dict.

    Returns ``{"mode": "full"}`` (upstream behaviour),
    ``{"mode": "edges", "edge_probs": {edge: p, ...}}`` with the probabilities
    normalised to sum to one, or the ``point_mass`` dict of
    ``point_mass_sampling.normalize_point_mass_config``. Accepts dicts,
    OmegaConf nodes and ``None``.
    """
    if cfg is None:
        return {"mode": "full"}
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg):
            cfg = OmegaConf.to_container(cfg, resolve=True)
    except ImportError:  # pragma: no cover - omegaconf is a hard dependency in practice
        pass
    if isinstance(cfg, str):
        cfg = {"mode": cfg}
    if not isinstance(cfg, Mapping):
        raise TypeError(f"timestep_sampling must be a mapping or mode string, got {type(cfg).__name__}")
    mode = str(cfg.get("mode", "full")).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"timestep_sampling.mode must be one of {VALID_MODES}, got {mode!r}")
    if mode == "full":
        return {"mode": "full"}
    if mode == "point_mass":
        from openwam.model.architectures.point_mass_sampling import normalize_point_mass_config

        return normalize_point_mass_config(cfg)

    raw = cfg.get("edge_probs") or {}
    unknown = sorted(set(raw) - set(EDGES))
    if unknown:
        raise ValueError(f"timestep_sampling.edge_probs has unknown edges {unknown}; valid: {EDGES}")
    probs = {e: float(raw.get(e, 0.0)) for e in EDGES}
    if any(p < 0 for p in probs.values()):
        raise ValueError(f"timestep_sampling.edge_probs must be non-negative, got {probs}")
    total = sum(probs.values())
    if total <= 0:
        # No probabilities given: uniform over the five paths.
        probs = {e: 1.0 / len(EDGES) for e in EDGES}
    else:
        probs = {e: p / total for e, p in probs.items()}
    return {"mode": "edges", "edge_probs": probs}


@dataclass
class EdgeSample:
    """Per-sample timestep assignment produced by :func:`sample_edge_timesteps`."""

    edge: torch.Tensor  # (B,) long, index into EDGES
    video_ids: torch.Tensor  # (B,) long, index into the video scheduler grid
    action_ids: torch.Tensor  # (B,) long, index into the action scheduler grid
    video_clean: torch.Tensor  # (B,) bool, video held at sigma == 0 (loss dropped)
    action_clean: torch.Tensor  # (B,) bool, action held at sigma == 0 (loss dropped)

    def edge_fractions(self) -> dict[str, float]:
        counts = torch.bincount(self.edge, minlength=len(EDGES)).float()
        frac = counts / max(int(self.edge.numel()), 1)
        return {f"edge_frac_{name}": float(frac[i]) for i, name in enumerate(EDGES)}


def sample_edge_timesteps(
    batch_size: int,
    *,
    num_video_timesteps: int,
    num_action_timesteps: int,
    edge_probs: Mapping[str, float],
    min_id: int = 0,
    max_id: Optional[int] = None,
    has_action: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> EdgeSample:
    """Draw one edge and one grid position per sample.

    Uses the global torch RNG (or ``generator``) so the trainer's per-step
    ``manual_seed`` makes the draw reproducible. Grid index 0 is pure noise
    (sigma 1) on both schedulers; the clean endpoint is signalled through the
    ``*_clean`` masks rather than an index, because sigma == 0 is not on the
    training grids (their last entry is sigma_min > 0).

    Args:
        batch_size: Number of samples.
        num_video_timesteps / num_action_timesteps: Grid lengths of the two
            schedulers (1000 in training).
        edge_probs: Mapping edge name -> probability (normalised here).
        min_id / max_id: Half-open position range on the video grid, i.e. the
            trainer's ``min/max_timestep_boundary`` already scaled to indices.
        has_action: Optional ``(B,)`` bool; ``False`` forces ``vp``.
        generator: Optional CPU generator.
    """
    if max_id is None:
        max_id = num_video_timesteps
    if not (0 <= min_id < max_id <= num_video_timesteps):
        raise ValueError(f"invalid position range [{min_id}, {max_id}) for a grid of {num_video_timesteps}")
    weights = torch.tensor([float(edge_probs.get(e, 0.0)) for e in EDGES], dtype=torch.float32)
    if weights.sum() <= 0:
        raise ValueError("edge_probs must contain at least one positive probability")
    edge = torch.multinomial(weights, batch_size, replacement=True, generator=generator)
    if has_action is not None:
        has_action = torch.as_tensor(has_action, dtype=torch.bool).reshape(-1)
        if has_action.numel() != batch_size:
            raise ValueError(f"has_action must have {batch_size} entries, got {has_action.numel()}")
        edge = torch.where(has_action, edge, torch.full_like(edge, _EDGE_INDEX["vp"]))

    pos = torch.randint(min_id, max_id, (batch_size,), generator=generator)
    if num_action_timesteps == num_video_timesteps:
        pos_a = pos
    else:  # rescale the shared progress onto the action grid
        pos_a = (pos.double() * num_action_timesteps / num_video_timesteps).long().clamp_(max=num_action_timesteps - 1)

    is_diag = edge == _EDGE_INDEX["diag"]
    is_vla = edge == _EDGE_INDEX["vla"]
    is_idm = edge == _EDGE_INDEX["idm"]
    is_vp = edge == _EDGE_INDEX["vp"]
    is_fdm = edge == _EDGE_INDEX["fdm"]

    video_ids = pos.clone()
    video_ids[is_vla] = 0  # pure noise
    video_ids[is_idm] = num_video_timesteps - 1  # placeholder: clean, loss masked
    action_ids = pos_a.clone()
    action_ids[is_vp] = 0  # pure noise
    action_ids[is_fdm] = num_action_timesteps - 1  # placeholder: clean, loss masked
    # diag keeps the same index on both grids (the sync inference pairing).
    assert bool(((video_ids[is_diag] == pos[is_diag]) & (action_ids[is_diag] == pos_a[is_diag])).all())

    return EdgeSample(
        edge=edge,
        video_ids=video_ids,
        action_ids=action_ids,
        video_clean=is_idm,
        action_clean=is_fdm,
    )


__all__ = ["EDGES", "VALID_MODES", "EdgeSample", "normalize_timestep_sampling", "sample_edge_timesteps"]
