# Few Actions Suffice, Diverse Videos Matter for World Action Models

Code and checkpoints to reproduce **Table 1** of the paper by inference only: no training is needed.

A world action model (WAM) trained on a few demonstrations **with** actions (video-action) and many
demonstrations **without** actions (video-only) matches a WAM trained with actions on every demonstration.
Video-only demonstrations train the video expert through the video loss alone; the action expert acts on
the future that the video expert imagines in one pass.

This repository is a fork of [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) (Apache 2.0). The
original OpenWAM README is kept as [README_OpenWAM.md](README_OpenWAM.md); installation and benchmark setup
follow it. Checkpoints: [huggingface.co/jiachenjiang/video-only-wam](https://huggingface.co/jiachenjiang/video-only-wam).

## Table 1

Success rate (%). The share r of video-action demonstrations is 20% on VLABench and 4% on RoboTwin 2.0.

| Training data | Checkpoint | In-dist. | Category | Common. | Instr. | Texture | Avg. |
|---|---|---|---|---|---|---|---|
| r video-action | `vlabench/few_action` | 60.4 | 27.4 | 46.2 | 50.6 | 35.4 | 44.0 |
| r video-action + (1−r) video-only | `vlabench/ours` | 82.2 | 40.2 | 59.8 | 73.2 | 47.0 | 60.5 |
| 100% video-action | `vlabench/all_action` | 83.8 | 40.0 | 58.8 | 69.9 | 48.3 | 60.1 |

| Training data | Checkpoint | Clean | Random. | Avg. |
|---|---|---|---|---|
| r video-action | `robotwin/few_action` | 74.3 | 76.2 | 75.3 |
| r video-action + (1−r) video-only | `robotwin/ours` | 87.3 | 88.0 | 87.7 |
| 100% video-action | `robotwin/all_action` | 90.1 | 89.1 | 89.6 |

VLABench columns are Tracks 1 (in-distribution), 2, 3, 4 and 6, with 50 episodes per task (Track 2 has
10 episodes for `insert_flower`). RoboTwin 2.0 uses its 50 tasks with 20 episodes per task in clean and in
randomized scenes. Every number is the mean over tasks.

## 1. Install

You need three Python environments, as in OpenWAM: the policy server (this repository) and one simulator
client per benchmark. They talk over a local WebSocket.

1. **Policy server.** Follow *Installation* in [README_OpenWAM.md](README_OpenWAM.md) (Docker, or
   `pip install torch==2.7.1 ...` then `pip install -e .`). One GPU per server; each checkpoint takes 25 GB of
   GPU memory in bf16. We used H100 80 GB GPUs.
2. **VLABench client.** Follow [benchmarks/vlabench/README.md](benchmarks/vlabench/README.md), §1. We used
   VLABench commit `cf588fe60c0c7282174fe979f5913170cfe69017`.
3. **RoboTwin 2.0 client.** Follow [benchmarks/robotwin/README.md](benchmarks/robotwin/README.md), §1. We used
   RoboTwin commit `0aeea2d669c0f8516f4d5785f0aa33ba812c14b4` and the versions listed there.

## 2. Download the checkpoints

```bash
pip install -U huggingface_hub
python reproduce/download_checkpoints.py                  # all six models, ~149 GB
python reproduce/download_checkpoints.py vlabench/ours    # or a single model, ~25 GB
```

Each model lands in `checkpoints/<benchmark>/<model>/` and holds the full model (video expert, action
expert, VAE and text encoder), its normalization statistics and its tokenizer.

## 3. Evaluate

Run from the repository root. Each script starts one policy server per GPU in fast-policy mode
(`--denoise-mode vla --denoise-steps 10`), runs the simulators and prints the Table 1 row.

**VLABench** (five tracks, about 5 GPU-hours per track and model on H100):

```bash
export VLABENCH_PATH=/path/to/VLABench
export VLABENCH_PYTHON=/path/to/envs/vlabench/bin/python
for m in few_action ours all_action; do
    bash reproduce/eval_vlabench.sh checkpoints/vlabench/$m results/vlabench/$m [n_gpus]
done
python reproduce/summarize_vlabench.py results/vlabench/ours     # re-print a finished row
```

**RoboTwin 2.0** (clean and randomized scenes, 50 to 120 GPU-hours per model on H100 with 3 simulators per GPU):

```bash
export ROBOTWIN_PATH=/path/to/RoboTwin
export ROBOTWIN_PYTHON=/path/to/envs/robotwin/bin/python
for m in few_action ours all_action; do
    bash reproduce/eval_robotwin.sh checkpoints/robotwin/$m results/robotwin/$m [n_gpus] [clients_per_gpu]
done
python reproduce/summarize_robotwin.py results/robotwin/ours/demo_randomized
python reproduce/summarize_robotwin.py --compare results/robotwin/all_action/demo_randomized results/robotwin/ours/demo_randomized
```

Both scripts resume: rerunning the same command skips finished tasks.

## Notes on reproducibility

- The evaluation is seeded: every model sees the same test scenes, so differences between models are paired.
- In `select_mahjong`, MuJoCo occasionally raises a physics exception; the harness drops that episode. Our
  runs dropped 1 to 10 of its 50 episodes per track, so a reproduction can differ by a few tenths of a point.
- RoboTwin's randomized test scenes use textures that never appear in training (`eval_mode`).
- Results on other GPU types or drivers can differ slightly because of floating-point non-determinism.

## What this fork changes in OpenWAM

- **Fast imagined-future policy** (`--denoise-mode vla`): the video expert predicts the future frames from
  noise in one pass, and the action expert denoises the action chunk while attending to these features.
- **Training with video-only demonstrations**: mixtures of video-action and video-only sources
  (`configs/dataloader/*cotrain*.yaml`, `robotwin_share.yaml`); video-only samples contribute only the video
  loss. Timestep sampling for the fast policy: `openwam/model/architectures/point_mass_sampling.py`.
- **Attention masks** (`openwam/model/architectures/utils/mask_modes.py`): `action_sees_video` (ours) and
  `isolated` (current-frame policy in the style of Fast-WAM).
- **Evaluation**: per-episode logs with resume for VLABench, one policy per WebSocket connection, and
  on-demand rendering for RoboTwin clients (`OPENWAM_RT_LAZY_OBS=0` turns it off; outcomes are identical).

## License

Apache 2.0, as OpenWAM. See [LICENSE](LICENSE).
