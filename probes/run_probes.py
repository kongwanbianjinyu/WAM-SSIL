#!/usr/bin/env python3
"""The two probes of the paper (Sec. 5.1, Fig. 4 and 5; protocol in Sec. C.1).

The policy has two parts. Future prediction: the video expert maps the current frame f0 and the conditioning c
(instruction, robot state) to an imagined future. Action readout: the action expert reads an action chunk off that
future. The ground-truth (GT) future F of a demonstration window sits between the two parts, and each probe
measures one side of it:

    e_fp   future-prediction error (Eq. 4). The video expert receives f0, c and pure noise in place of the future
           (tau = 1, its input at test time). One pass gives the estimate F_hat = eps_F - u(f0, eps_F, 1; c).
           e_fp = sum ||F_hat - F||^2 / sum ||f0_copied - F||^2 over the windows, in the latent space of the video
           autoencoder. A model that predicts no change has e_fp = 1.
    e_ro   action readout error (Eq. 6). The action expert denoises the chunk in 10 steps while the video expert
           receives the GT future at a small noise level, F^tau = (1 - tau) F + tau eps_F with tau = 0.25, with the
           instruction and the state. e_ro is the mean distance (mm) between the predicted and the GT end-effector
           positions over the chunk; steps past the end of a demonstration are left out.
    e_ol   open-loop error: e_ro with pure noise in place of the future (tau = 1), i.e. the whole policy as it runs
           at test time. e_ol - e_ro is the error that future prediction adds.

Every model receives the same windows (a fixed stride over the split) and the same noise, so differences between
models are paired over windows. The defaults reproduce the paper's numbers; changing --n or --batch changes the
windows or the noise draws.

  python probes/run_probes.py checkpoints/vlabench/ours --data-dir /path/to/vlabench_data
  python probes/run_probes.py checkpoints/vlabench/ours --data-dir /path/to/vlabench_data --splits holdout,VO100_all,L10

Splits are keys of the manifest probes/splits/vlabench_task_balanced_split.json: `holdout` (200 demonstrations that
no model trains on, 20 per task), `L100` (the 20% video-action demonstrations), `VO100_all` (the other 80%, video-only
for the mixed model) and `L10` (the 2% video-action demonstrations, the training windows of Tab. 13).
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "splits" / "vlabench_task_balanced_split.json"
# Keys of the model inputs that only the training loop uses.
TRAINING_ONLY = ("use_gradient_checkpointing", "use_gradient_checkpointing_offload", "action_is_pad", "video_is_pad",
                 "route_fdm", "mode_probs", "tau_type_probs", "max_timestep_boundary", "min_timestep_boundary",
                 "timestep_sampling")


def fixed_noise(shape, seed: int, device, dtype) -> torch.Tensor:
    """Noise drawn on the CPU, so that one seed gives the same tensor on every GPU."""
    generator = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFF)
    return torch.randn(*shape, generator=generator).to(device=device, dtype=dtype)


def load_model(ckpt_dir: str, ckpt_name: str | None, device: str):
    from openwam.deploy.model_loader import load_from_checkpoint_dir

    cfg, model = load_from_checkpoint_dir(ckpt_dir, device=device, ckpt_name=ckpt_name)
    model.eval()
    model.set_training_runtime()  # prepare_inputs reads the flags this installs; the defaults are what we need
    return cfg, model


def probe_windows(cfg, split: str, data_dir: str, manifest: str):
    """The model's own reader (canvas, normalization, action layout) on one split of the manifest, actions kept."""
    from openwam.dataloader.registry import build_dataset

    loader = cfg.dataloader
    source = loader.datasets.labeled if "datasets" in loader else loader
    source = OmegaConf.create(OmegaConf.to_container(source, resolve=True))
    source.dataset_dir = data_dir
    source.episode_split = {"manifest": manifest, "key": split, "role": "holdout"}  # role=holdout keeps the actions
    if source.get("color_jitter") is not None:
        source.color_jitter.enabled = False  # the only random element of the reader
    return build_dataset(source, split="train")


@torch.no_grad()
def encode(model, samples):
    """Encode a batch once (video autoencoder, text encoder); both probes reuse the latents."""
    inputs = model.prepare_inputs(list(samples))
    actions = inputs.pop("actions")
    pad = inputs.get("action_is_pad")
    for key in TRAINING_ONLY:
        inputs.pop(key, None)
    return inputs, actions, pad


def model_kwargs(inputs, *, keep_state: bool):
    """Split the encoded inputs into the proprio tensor and the remaining keyword arguments of the model."""
    kwargs = dict(inputs)
    proprio = kwargs.pop("proprio", None)
    proprio_mask = kwargs.pop("proprio_mask", None)
    if proprio is not None:
        batch = proprio.shape[0]
        keep = torch.full((batch, 1), bool(keep_state), dtype=torch.bool, device=proprio.device)
        if proprio_mask is not None:
            keep = keep & proprio_mask.to(device=proprio.device, dtype=torch.bool).reshape(batch, -1).any(dim=1, keepdim=True)
        kwargs["_proprio_sample_mask"] = keep
    return proprio, kwargs


def noised_future(inputs, eps, tau: float):
    """F^tau = (1 - tau) F + tau eps, with the clean current frame in the first latent frame."""
    latents = (1.0 - tau) * inputs["input_latents"] + tau * eps
    if inputs.get("first_frame_latents") is not None:
        latents = latents.clone()
        latents[:, :, 0:1] = inputs["first_frame_latents"]
    return latents


@torch.no_grad()
def future_prediction_error(model, inputs, eps, *, seed: int):
    """Per window: squared error of the one-pass estimate F_hat and of the copied current frame, against F."""
    device, dtype = model.device, model.dtype
    future = inputs["input_latents"]
    batch = future.shape[0]
    n_video = float(getattr(model.video_backbone.scheduler, "num_train_timesteps", 1000))
    n_action = float(getattr(model.action_scheduler, "num_train_timesteps", 1000))
    proprio, kwargs = model_kwargs(inputs, keep_state=True)
    kwargs["latents"] = noised_future(inputs, eps, 1.0)
    # The video expert never attends to the action tokens; they are pure noise here, as at the first step of the policy.
    action_noise = fixed_noise((batch, kwargs.pop("_horizon"), model.action_dim), seed, device, dtype)
    velocity, _ = model(action_noise, torch.full((batch,), n_action, device=device, dtype=dtype), proprio=proprio,
                        **kwargs, timestep=torch.full((batch,), n_video, device=device, dtype=dtype))
    # At tau = 1 the velocity target is eps - F, so F_hat - F = (eps - u) - F = (eps - F) - u.
    estimate_error = ((eps - future).float() - velocity.float())[:, :, 1:] ** 2
    copy_error = (future.float()[:, :, 1:] - future.float()[:, :, 0:1]) ** 2
    return estimate_error.mean(dim=(1, 2, 3, 4)), copy_error.mean(dim=(1, 2, 3, 4))


@torch.no_grad()
def read_actions(model, inputs, eps, *, tau: float, action_grid, seed: int):
    """Denoise an action chunk while the video expert receives the GT future at noise level tau (1 = pure noise)."""
    device, dtype = model.device, model.dtype
    batch = inputs["input_latents"].shape[0]
    scheduler = model.action_scheduler
    n_action = float(getattr(scheduler, "num_train_timesteps", 1000))
    n_video = float(getattr(model.video_scheduler, "num_train_timesteps", 1000))
    proprio, kwargs = model_kwargs(inputs, keep_state=True)
    horizon = kwargs.pop("_horizon")
    kwargs["latents"] = noised_future(inputs, eps, tau)
    video_t = torch.full((batch,), tau * n_video, device=device, dtype=dtype)
    chunk = fixed_noise((batch, horizon, model.action_dim), seed, device, dtype)
    # Action dimensions that this robot does not use stay on their analytic noise path, as at test time.
    inactive = model._resolve_inactive_action_dims(None, device)
    start = chunk[..., inactive].clone() if inactive is not None else None
    for t, t_next in zip(action_grid[:-1], action_grid[1:]):
        _, velocity = model(chunk, torch.full((batch,), t, device=device, dtype=dtype), proprio=proprio, **kwargs,
                            timestep=video_t)
        chunk = scheduler.flow_step(velocity, t / n_action, t_next / n_action, chunk)
        if inactive is not None:
            chunk[..., inactive] = start * (t_next / n_action)
    return chunk.float()


def position_error_mm(model, predicted, target, valid):
    """Mean distance (mm) between predicted and GT end-effector positions over the valid steps of each window."""
    errors = []
    for chunk, gt, ok in zip(predicted.cpu().numpy(), target.cpu().numpy(), valid.cpu().numpy()):
        raw = np.asarray(model.normalizer.unnormalize(chunk))[ok, :3]
        raw_gt = np.asarray(model.normalizer.unnormalize(gt))[ok, :3]
        errors.append(float(np.linalg.norm(raw - raw_gt, axis=-1).mean() * 1000.0))
    return errors


def run_split(model, cfg, split: str, args, action_grid):
    dataset = probe_windows(cfg, split, args.data_dir, args.manifest)
    indices = list(range(0, len(dataset), max(1, len(dataset) // args.n)))[: args.n]
    print(f"split {split}: {len(dataset)} windows, using {len(indices)}", flush=True)
    rows = []
    for first in range(0, len(indices), args.batch):
        samples = [dataset[i] for i in indices[first : first + args.batch]]
        inputs, actions, pad = encode(model, samples)
        inputs["_horizon"] = int(actions.shape[1])
        target = actions.float().to(model.device)
        valid = torch.ones(target.shape[:2], dtype=torch.bool, device=model.device)
        if pad is not None:
            not_pad = ~pad.to(model.device)
            valid = not_pad[..., 0] if not_pad.dim() == 3 else not_pad
        # Noise is fixed by (split, batch): the same for every model and checkpoint.
        seed = 7919 * (zlib.crc32(split.encode()) % 1000) + first
        eps = fixed_noise(tuple(inputs["input_latents"].shape), seed + 18, model.device, model.dtype)
        estimate_mse, copy_mse = future_prediction_error(model, dict(inputs), eps, seed=seed + 1)
        readout = read_actions(model, dict(inputs), eps, tau=args.tau, action_grid=action_grid, seed=seed + 1)
        open_loop = read_actions(model, dict(inputs), eps, tau=1.0, action_grid=action_grid, seed=seed + 1)
        e_ro = position_error_mm(model, readout, target, valid)
        e_ol = position_error_mm(model, open_loop, target, valid)
        for j, sample in enumerate(samples):
            rows.append({"task": str(sample["prompt"])[:60], "estimate_mse": float(estimate_mse[j]),
                         "copy_mse": float(copy_mse[j]), "readout_mm": e_ro[j], "open_loop_mm": e_ol[j]})
    column = lambda key: np.array([row[key] for row in rows])  # noqa: E731
    standard_error = lambda key: float(column(key).std(ddof=1) / np.sqrt(len(rows)))  # noqa: E731
    summary = {"n": len(rows),
               "future_prediction_error": float(column("estimate_mse").sum() / column("copy_mse").sum()),
               "readout_error_mm": float(column("readout_mm").mean()), "readout_error_mm_se": standard_error("readout_mm"),
               "open_loop_error_mm": float(column("open_loop_mm").mean()),
               "open_loop_error_mm_se": standard_error("open_loop_mm")}
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ckpt_dir", help="model directory with config.yaml, e.g. checkpoints/vlabench/ours")
    parser.add_argument("--data-dir", required=True, help="VLABench demonstrations (LeRobot format, see the README)")
    parser.add_argument("--ckpt-name", default=None, help="weight file in ckpt_dir (default: the latest)")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="split file with the episode lists")
    parser.add_argument("--splits", default="holdout", help="comma list of manifest keys")
    parser.add_argument("--n", type=int, default=128, help="windows per split, at a fixed stride")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tau", type=float, default=0.25, help="noise level of the GT future in the readout probe")
    parser.add_argument("--steps", type=int, default=10, help="action denoising steps")
    parser.add_argument("--out", default=None, help="JSON file for the summary and the per-window values")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg, model = load_model(args.ckpt_dir, args.ckpt_name, args.device)
    shift = getattr(model.action_backbone, "shift_action", None) or 5.0
    model.action_scheduler.set_timesteps(args.steps, shift=shift)
    action_grid = [float(t) for t in model.action_scheduler.timesteps.tolist()] + [0.0]

    started = time.time()
    summary, rows = {}, {}
    for split in args.splits.split(","):
        summary[split], rows[split] = run_split(model, cfg, split, args, action_grid)

    print(f"\n{args.ckpt_dir}  (tau = {args.tau:g}, {args.steps} action steps, {(time.time() - started) / 60:.1f} min)")
    print(f"{'split':<12} {'windows':>7} {'e_fp':>7} {'e_ro (mm)':>14} {'e_ol (mm)':>14}")
    for split, s in summary.items():
        print(f"{split:<12} {s['n']:>7} {s['future_prediction_error']:>7.3f} "
              f"{s['readout_error_mm']:>8.1f} ±{s['readout_error_mm_se']:>4.1f} "
              f"{s['open_loop_error_mm']:>8.1f} ±{s['open_loop_error_mm_se']:>4.1f}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        record = {"ckpt_dir": args.ckpt_dir, "ckpt_name": args.ckpt_name, "tau": args.tau, "steps": args.steps,
                  "summary": summary, "rows": rows}
        out.write_text(json.dumps(record, indent=1))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
