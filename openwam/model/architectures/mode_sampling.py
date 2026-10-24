"""Per-sample training modes: which token groups a sample presents, and which one it is scored on.

One block-causal mask over ``[T, C, F, A]`` (text, clean context frame, future frames, action
chunk): every group sees itself and the groups before it, so C never sees F or A, and F never
sees A (there is no forward-dynamics path). A mode is the set of groups that are present:

    mode     present          noised + scored   learns        attention (per sample)
    video    T, C, F          F                 p(F | C)      ``attention_mask_mode``: F does not
                                                              read A, so A's slot is inert
    idm      T, C, F (clean)  A                 q(A | C, F)   ``attention_mask_mode``: A reads C, F
    policy   T, C, A          A                 p(A | C)      ``policy_attention_mask_mode``: A reads
                                                              C only, so F is absent for A

The sequence keeps a fixed length -- a mode is realised by the attention mask and the loss
weights, not by dropping tokens. A token that is absent for a mode sits at pure noise
(``sigma = 1``) and carries no loss: F in the policy mode, A in the video mode. In the policy
mode no query that matters can reach F (A reads only C, and C reads only C), so its action
prediction is exactly the one an ``[T, C, A]`` sequence would give, and exactly what the fast
policy computes at deploy.

Each source of a co-training mixture declares its mode probabilities (reader kwarg ``modes``);
every sample draws its own mode. A sample without any action label can only take ``video``.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import torch

MODES: tuple[str, ...] = ("policy", "idm", "video")
POLICY, IDM, VIDEO = 0, 1, 2


def _to_plain(cfg):
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)
    except ImportError:  # pragma: no cover - omegaconf is a hard dependency in practice
        pass
    return cfg


def normalize_mode_probs(modes) -> Optional[np.ndarray]:
    """``{policy: p, idm: p, video: p}`` (omitted modes = 0) -> normalised ``(3,)`` float32, or None."""
    modes = _to_plain(modes)
    if modes is None:
        return None
    if not isinstance(modes, Mapping):
        raise TypeError(f"modes must be a mapping {{policy, idm, video}} -> probability, got {type(modes).__name__}")
    unknown = sorted(set(modes) - set(MODES))
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; choose from {MODES}")
    probs = np.array([float(modes.get(m, 0.0) or 0.0) for m in MODES], dtype=np.float64)
    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError(f"mode probabilities must be finite and >= 0, got {dict(zip(MODES, probs))}")
    if probs.sum() <= 0:
        raise ValueError("at least one mode needs a positive probability")
    return (probs / probs.sum()).astype(np.float32)


def normalize_mode_sampling(cfg=None) -> dict:
    """Validate the ``training.mode_sampling`` block (knobs shared by every source).

    ``idm_drop_proprio``        withhold the proprio token from every idm sample. The idm labels
                                action-free video, which has no robot state, so it must be trained
                                without one -- and with the state an absolute-pose IDM is trivial.
    ``policy_proprio_dropout``  probability of withholding it from a policy sample, so that the
                                no-proprio policy -- what pseudo-labelled clips train -- is a legal
                                input before any of them arrive (cf. instruction dropout).
    """
    cfg = _to_plain(cfg) or {}
    if not isinstance(cfg, Mapping):
        raise TypeError(f"mode_sampling must be a mapping, got {type(cfg).__name__}")
    unknown = sorted(set(cfg) - {"idm_drop_proprio", "policy_proprio_dropout"})
    if unknown:
        raise ValueError(f"unknown training.mode_sampling key(s) {unknown}")
    p = float(cfg.get("policy_proprio_dropout", 0.0) or 0.0)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"policy_proprio_dropout must lie in [0, 1], got {p}")
    return {"idm_drop_proprio": bool(cfg.get("idm_drop_proprio", True)), "policy_proprio_dropout": p}


def sample_modes(mode_probs: torch.Tensor, has_action: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Draw one mode id per sample from its ``(B, 3)`` probabilities (global torch RNG, CPU).

    Samples whose action labels are all padding are forced to ``video``; a source that gives
    such samples zero video probability is a configuration error.
    """
    probs = mode_probs.detach().to(device="cpu", dtype=torch.float64).clone()
    if probs.dim() != 2 or probs.shape[1] != len(MODES):
        raise ValueError(f"mode_probs must be (B, {len(MODES)}), got {tuple(probs.shape)}")
    if has_action is not None:
        no_action = ~has_action.to(device="cpu", dtype=torch.bool)
        if bool((no_action & (probs[:, VIDEO] <= 0)).any()):
            raise ValueError(
                "a sample without action labels can only train the video mode, but its source gives "
                "the video mode probability 0"
            )
        probs[no_action] = torch.tensor([0.0, 0.0, 1.0], dtype=probs.dtype)
    return torch.multinomial(probs, 1).squeeze(1)


__all__ = [
    "IDM",
    "MODES",
    "POLICY",
    "VIDEO",
    "normalize_mode_probs",
    "normalize_mode_sampling",
    "sample_modes",
]
