# VLABench client

Evaluation runs two processes: the **policy server** (this repository's environment, holds the model) and the
**VLABench client** (its own environment, runs the simulator). They talk over a local WebSocket
([wire protocol](https://github.com/OpenWAM-Official/OpenWAM/blob/main/benchmarks/README.md)), so the two environments never interfere. This guide comes from
[OpenWAM](https://github.com/OpenWAM-Official/OpenWAM); the per-episode log with resume is our addition.

Commands below assume conda at `/path/to/miniconda3`, this repository at `/path/to/WAM-SSIL`, and the VLABench
checkout at `/path/to/VLABench`. We used VLABench commit `cf588fe60c0c7282174fe979f5913170cfe69017`.

## 1. Environment setup

VLABench pins `numpy==1.25.0` / `mujoco==3.2.2` / `dm_control==1.0.22` — a separate env is mandatory:

```bash
/path/to/miniconda3/bin/conda create -n vlabench python=3.10 -y
conda activate vlabench
git clone https://github.com/OpenMOSS/VLABench.git /path/to/VLABench && cd /path/to/VLABench
# Evaluation-only install (recommended for OpenWAM evaluation):
pip install \
  'numpy==1.25.0' 'scipy==1.14.0' 'mujoco==3.2.2' 'dm_control==1.0.22' \
  'opencv-python<4.12' 'gym==0.26.2' 'gymnasium==0.29.1' \
  'mediapy==1.2.0' 'h5py==3.11.0' 'imageio>=2.34' \
  'Pillow>=10' 'PyYAML>=6' 'websockets>=16,<17' 'open3d==0.18.0' \
  colorlog colorama openai 'rtree==1.2.0' networkx gdown
pip install -e src/rrt-algorithms --no-deps --no-build-isolation
pip install -e . --no-deps
python scripts/download_assets.py            # ~17 GB of scene/object assets

# Optional full training/data-conversion install:
# pip install -r requirements.txt
```

The evaluation-only path intentionally does not install the pinned LeRobot
commit from `requirements.txt`. That old commit currently declares
`pyav>=12.0.5`, but there is no usable `pyav` distribution for this setup, so
installing the entire file fails during dependency resolution. LeRobot is only
needed for dataset conversion/training and is not imported by the OpenWAM
VLABench evaluator. If training or conversion is required, install LeRobot in
a separate environment and resolve its `pyav` dependency there.

For headless Linux machines, the MuJoCo EGL runtime must also be available. With
conda this can be installed without root access:

```bash
conda install -n vlabench -c conda-forge libegl mesalib libglvnd -y
# The evaluator imports torch at module import time; CPU Torch is sufficient
# because policy inference runs in the separate OpenWAM server environment.
conda install -n vlabench -c pytorch -c conda-forge pytorch=2.5.* cpuonly -y
```

After installing, return to this repository before running its scripts:

```bash
cd /path/to/WAM-SSIL
```

Verify (`env` needs no GPU/checkpoint/server):

```bash
VLABENCH_PATH=/path/to/VLABench VLABENCH_PYTHON=/path/to/miniconda3/envs/vlabench/bin/python \
bash benchmarks/vlabench/run_smoke.sh env select_fruit
```

<details>
<summary><b>Constraints (details)</b></summary>

- Pin the VLABench commit for reproducible scores. The evaluator imports VLABench
  environments/tasks/robots directly (the WebSocket wire adapter itself is
  benchmark-agnostic), so an unpinned `main` can change task behavior. Caveats:
  `track_5` seeded episodes reproduce only per-commit, and a few tasks may fail to
  instantiate on current `main`.
- OS packages for EGL: `libglu1-mesa`, `libgl1-mesa-dri`, `libgl1-mesa-glx`. `MUJOCO_GL=egl` is exported by the launch scripts.
- `VLABENCH_PATH` is required by every command below; `VLABENCH_PYTHON` defaults to `python` on PATH.
- `run_smoke.sh loop select_fruit` runs a full closed loop against an in-process mock (append `8 127.0.0.1:8848` to use a real server).

</details>

## 2. Evaluate

[`reproduce/eval_vlabench.sh`](../../reproduce/eval_vlabench.sh) starts the policy servers and runs the five tracks
of the paper for one checkpoint (see the [main README](../../README.md#evaluation)). To run a single task or track
by hand, start a server and call the client; the arguments are `<task|all> [track] [n_episodes] [port] [host]`:

```bash
bash scripts/deploy.sh checkpoints/vlabench/ours --port 8848 --denoise-mode vla --denoise-steps 10

VLABENCH_PATH=/path/to/VLABench VLABENCH_PYTHON=/path/to/miniconda3/envs/vlabench/bin/python \
bash benchmarks/vlabench/single_eval.sh select_fruit track_1_in_distribution 50 8848
```

**One policy server per concurrent simulator**: two simulators that share one port corrupt each other's action
chunks.

<details>
<summary><b>Notes & troubleshooting</b></summary>

- Tracks: `track_1_in_distribution`, `track_2_cross_category`, `track_3_common_sense`, `track_4_semantic_instruction`, `track_5_cross_task`, `track_6_unseen_texture`.
- `track_5` ships no episode config: give `single_eval.sh` an explicit task (not `all`), or let `multi_eval.sh` use `VLABENCH_TRACK5_TASKS` / its default 10-task held-out split.
- Expected, not bugs: `Failed to converge after 99 steps` (IK giving up; frequent for undertrained ckpts), ~1% `PhysicsError mjWARN_BADQACC` (upstream MuJoCo), `get_intention_score raised KeyError` note (NaN fallback; success/progress survive).
- Budget 30-60 min per task per process (RGB+depth+segmentation every step, plus IK).
- Camera frames are pre-resized client-side to the training reader's L-shape
  slot sizes — head `320x256`, wrists `160x128`, Pillow LANCZOS — via
  `resize_for_lshape_slot`, so the server's same-size paste is geometrically a
  no-op. VLABench renders every camera at `480x480`, so without this the eval
  images would not match the resize the training data went through. Slot-to-
  camera indices are in `openwam2vlabench_interface.py`; the wire image
  contract is in OpenWAM's [client guide](https://github.com/OpenWAM-Official/OpenWAM/blob/main/benchmarks/README.md).
- `policy_config.yml` is preconfigured for the released checkpoints; use `POLICY_CONFIG_PATH` for a custom copy.
- Results: `benchmarks/vlabench/_eval_out/` (override `VLABENCH_SAVE_DIR`) —
  OpenWAM writes per-track `evaluation_result.json`, while VLABench writes
  per-task `detail_info.json`; `multi_eval.sh` merges into
  `combined_results.json` with logs under `_eval_out/logs/`. The requested
  episode budget is not necessarily the number of valid records: the evaluator
  catches failed episodes, so inspect logs and `detail_info.json` before quoting
  a score.

</details>
