"""Simple-WAM + IDM: one set of weights deployed at the two ends of the video noise axis.

Under ``attention_mask_mode=action_sees_video`` the action chunk reads the video stream but the
video never reads the actions, so the video expert's features do not depend on the action noise
level. That makes two points on the video axis deployable from one model:

    deploy   tau = 1 (pure noise)   the fast policy (Simple-WAM): the video stream runs once on
                                    noise -- its one-step expectation of the future -- and the
                                    action chunk denoises while reading it (deploy ``vla``)
    idm      tau = tau_idm (0)      the inverse-dynamics labeller: the RECORDED future is the video
                                    input, read with a LOCAL context (empty prompt, no proprio) so
                                    the label comes from the frames, not from the task

The upstream sampler (uniform over the 1000-step grid) almost never reaches either point: tau = 1
is one grid entry in 1000 and tau = 0 is not on the grid at all. So every training sample draws a
TYPE that puts probability mass on them, on top of the upstream full-plane draw:

    type      tau (video)    sigma (action)   context                               loss
    deploy    1              S_a(u)           full; proprio withheld w.p. p         L_act + w1 * L_vid
    idm       tau_idm        S_a(u)           local (empty prompt, no proprio)      L_act
                                              w.p. r, else full
    interior  S(u)           S_a(u)           full                                  L_act + L_vid

``w1`` (``tau1_video_weight``) replaces the video loss weight at tau = 1: the BSMNTW schedule is
exactly 0 at grid index 0, so without it the deploy point would get no video loss at all. At
tau = 0 the video target (eps - y) cannot be predicted from a clean input, so idm samples carry no
video loss; their only gradient into the video expert is the action loss through A -> V.

Each source declares its type probabilities with the reader kwarg ``tau_types``; samples of a
source without them use ``timestep_sampling.type_probs``. A sample without action labels
(video-only data) cannot take ``idm`` -- it would carry no loss at all -- so its idm mass is
dropped and the rest renormalised.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import torch

TYPES: tuple[str, ...] = ("deploy", "idm", "interior")
DEPLOY, IDM, INTERIOR = 0, 1, 2

# Defaults of the ``training.timestep_sampling`` keys this mode reads (plan of 2026-10-10, config A2).
DEFAULTS = {
    "type_probs": {"deploy": 0.45, "idm": 0.15, "interior": 0.40},
    "tau1_video_weight": 1.0,
    "idm_video_sigma": 0.0,
    "idm_null_context": 1.0,
    "deploy_proprio_dropout": 0.2,
}


def _to_plain(cfg):
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)
    except ImportError:  # pragma: no cover - omegaconf is a hard dependency in practice
        pass
    return cfg


def normalize_type_probs(types) -> Optional[np.ndarray]:
    """``{deploy: p, idm: p, interior: p}`` (omitted types = 0) -> normalised ``(3,)`` float32, or None."""
    types = _to_plain(types)
    if types is None:
        return None
    if not isinstance(types, Mapping):
        raise TypeError(f"tau types must be a mapping {{deploy, idm, interior}} -> probability, got {type(types).__name__}")
    unknown = sorted(set(types) - set(TYPES))
    if unknown:
        raise ValueError(f"unknown tau type(s) {unknown}; choose from {TYPES}")
    probs = np.array([float(types.get(t, 0.0) or 0.0) for t in TYPES], dtype=np.float64)
    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError(f"tau type probabilities must be finite and >= 0, got {dict(zip(TYPES, probs))}")
    if probs.sum() <= 0:
        raise ValueError("at least one tau type needs a positive probability")
    return (probs / probs.sum()).astype(np.float32)


def normalize_point_mass_config(cfg: Mapping) -> dict:
    """Validate the point-mass keys of ``training.timestep_sampling`` (missing keys take DEFAULTS)."""
    cfg = dict(_to_plain(cfg) or {})

    def _prob(key):
        p = float(cfg.get(key, DEFAULTS[key]))
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"timestep_sampling.{key} must lie in [0, 1], got {p}")
        return p

    w1 = float(cfg.get("tau1_video_weight", DEFAULTS["tau1_video_weight"]))
    if not (np.isfinite(w1) and w1 >= 0):
        raise ValueError(f"timestep_sampling.tau1_video_weight must be finite and >= 0, got {w1}")
    sigma_idm = float(cfg.get("idm_video_sigma", DEFAULTS["idm_video_sigma"]))
    if not 0.0 <= sigma_idm < 1.0:
        raise ValueError(f"timestep_sampling.idm_video_sigma must lie in [0, 1), got {sigma_idm}")
    type_probs = cfg.get("type_probs")
    return {
        "mode": "point_mass",
        "type_probs": normalize_type_probs(DEFAULTS["type_probs"] if type_probs is None else type_probs).tolist(),
        "tau1_video_weight": w1,
        "idm_video_sigma": sigma_idm,
        "idm_null_context": _prob("idm_null_context"),
        "deploy_proprio_dropout": _prob("deploy_proprio_dropout"),
    }


def sample_types(type_probs: torch.Tensor, has_action: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Draw one type id per sample from its ``(B, 3)`` probabilities (global torch RNG, CPU).

    A sample whose action labels are all padding cannot take ``idm`` (clean video, no action:
    nothing to score); its idm probability is dropped and the rest renormalised. A source that
    gives such samples only ``idm`` is a configuration error.
    """
    probs = type_probs.detach().to(device="cpu", dtype=torch.float64).clone()
    if probs.dim() != 2 or probs.shape[1] != len(TYPES):
        raise ValueError(f"type_probs must be (B, {len(TYPES)}), got {tuple(probs.shape)}")
    if has_action is not None:
        no_action = ~has_action.to(device="cpu", dtype=torch.bool)
        probs[no_action, IDM] = 0.0
        if bool((probs[no_action].sum(dim=1) <= 0).any()):
            raise ValueError(
                "a sample without action labels cannot take the idm type, and its source gives deploy and "
                "interior probability 0"
            )
    return torch.multinomial(probs, 1).squeeze(1)


__all__ = [
    "DEFAULTS",
    "DEPLOY",
    "IDM",
    "INTERIOR",
    "TYPES",
    "normalize_point_mass_config",
    "normalize_type_probs",
    "sample_types",
]
