<h1 align="center">World Action Models Are Strong<br>Semi-Supervised Imitation Learners</h1>

<p align="center">
  <a href="https://kongwanbianjinyu.github.io/">Jiachen Jiang</a> &nbsp;·&nbsp;
  <a href="https://zheda-mai.github.io/">Zheda Mai</a> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=_A95xeEAAAAJ&amp;hl=en">Huminhao Zhu</a> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=XLOJ7R0AAAAJ&amp;hl=en">Yifei Yao</a> &nbsp;·&nbsp;
  <a href="https://zhihuizhu.github.io/">Zhihui Zhu</a>
  <br>
  The Ohio State University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.02020"><img src="https://img.shields.io/badge/arXiv-2612.02020-b31b1b.svg" alt="arXiv"></a>
  <a href="https://kongwanbianjinyu.github.io/WAM-SSIL/"><img src="https://img.shields.io/badge/Project-Page-1f6feb.svg" alt="Project page"></a>
  <a href="https://huggingface.co/jiachenjiang/video-only-wam"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffb000.svg" alt="Checkpoints"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2ea44f.svg" alt="License"></a>
</p>

<p align="center">
  <img src="figures/teaser.png" width="96%" alt="Three rows: a world action model trained on few video-action demonstrations reaches 44.0% success on VLABench; trained on the same few video-action demonstrations plus many video-only demonstrations it reaches 60.5%; trained with the actions of every demonstration it reaches 60.2%.">
</p>

<p align="center"><b>Many videos teach the future. A few actions teach the readout.</b></p>

This is the official code for the paper
**[World Action Models Are Strong Semi-Supervised Imitation Learners](https://arxiv.org/abs/2612.02020)**
(arXiv:2612.02020). It contains the checkpoints and scripts that reproduce the main results on VLABench and
RoboTwin 2.0, and the code of the two probes that explain them.

## Overview

Teleoperated actions are the costly part of a robot demonstration, and a demonstration without actions is easier
to collect. We study post-training a world action model (WAM) in the setting of semi-supervised imitation learning
(SSIL): a few *video-action* demonstrations of the target tasks and many *video-only* demonstrations of the same
tasks.

A WAM has two parts. The **video expert** imagines the future from the current frame and the instruction, and the
**action expert** reads an action chunk off this imagined future. The video loss applies to every demonstration and
the action loss only to the video-action ones, in a single training stage. We call the result the *mixed model*.

- **Few actions and many videos match all actions.** With 20% of the actions on VLABench and 4% on RoboTwin 2.0,
  the mixed model stays within 2 points of a model trained with the actions of every demonstration (60.5 vs. 60.2
  and 87.7 vs. 89.6), whereas the video-action demonstrations alone fall 16.2 and 14.3 points behind it.
- **No inferred actions.** Earlier SSIL methods first infer the missing actions with an inverse dynamics model or
  with latent actions. On the same WAM, none of them outperforms the video loss alone.
- **The two parts need different amounts of data.** Two probes measure each part on its own: future prediction
  needs many videos, with or without actions, and the action readout needs only a few video-action demonstrations.
- **A collection rule.** For a new condition, record video-only demonstrations first, and add a few video-action
  demonstrations only where the readout does not transfer.

## Main results

Success rate (%). The share of video-action demonstrations is 20% on VLABench and 4% on RoboTwin 2.0; the mixed
model uses the remaining demonstrations as video-only demonstrations. All three models share the pretrained
checkpoint, the recipe and the demonstrations (Fig. 1 and Tab. 7 of the paper).

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th rowspan="2" align="left">Checkpoint</th>
      <th colspan="6" align="center">VLABench</th>
      <th colspan="3" align="center">RoboTwin 2.0</th>
    </tr>
    <tr>
      <th>In-dist.</th><th>Category</th><th>Common.</th><th>Instr.</th><th>Texture</th><th>Avg.</th>
      <th>Clean</th><th>Random.</th><th>Avg.</th>
    </tr>
  </thead>
  <tbody align="center">
    <tr>
      <td align="left">Few-action</td><td align="left"><code>few_action</code></td>
      <td>60.4</td><td>27.4</td><td>46.2</td><td>50.6</td><td>35.4</td><td>44.0</td>
      <td>74.3</td><td>76.2</td><td>75.3</td>
    </tr>
    <tr>
      <td align="left"><b>Mixed (ours)</b></td><td align="left"><code>ours</code></td>
      <td><b>82.2</b></td><td><b>40.2</b></td><td><b>59.8</b></td><td><b>73.2</b></td><td><b>47.0</b></td><td><b>60.5</b></td>
      <td><b>87.3</b></td><td><b>88.0</b></td><td><b>87.7</b></td>
    </tr>
    <tr>
      <td align="left">All-action</td><td align="left"><code>all_action</code></td>
      <td>83.8</td><td>40.0</td><td>58.8</td><td>69.9</td><td>48.3</td><td>60.2</td>
      <td>90.1</td><td>89.1</td><td>89.6</td>
    </tr>
  </tbody>
</table>

The VLABench columns are Tracks 1 (in-distribution), 2, 3, 4 and 6 with 50 episodes per task; Track 2 has 10 episodes
for `insert_flower`. RoboTwin 2.0 uses its 50 tasks with 20 episodes per task in clean and in randomized scenes.
Every value is the mean over tasks. Bold marks our model, not the best value in a column.

## What is released

| | Content | Where |
|---|---|---|
| **Checkpoints** | Few-action, mixed and all-action models for VLABench and RoboTwin 2.0 (six models, 25 GB each) | [Hugging Face](https://huggingface.co/jiachenjiang/video-only-wam) |
| **Main results** | Scripts that evaluate a checkpoint and print its row of the table above; inference only | [`reproduce/`](reproduce) |
| **Probes** | Future-prediction probe and action readout probe, with the data split of the paper | [`probes/`](probes) |
| **Model** | The WAM, its training with video-only demonstrations and its policy server | [`openwam/`](openwam), [`configs/`](configs) |

The model follows [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) and post-trains its released OpenWAM-α
checkpoint; `openwam/` is the OpenWAM package with our changes ([listed below](#changes-to-openwam)).

## Installation

Evaluation uses three Python environments that talk over a local WebSocket: the policy server (this repository)
and one simulator client per benchmark.

**1. Policy server** (Python ≥ 3.10; we used PyTorch 2.7.1 with CUDA 12.8):

```bash
git clone https://github.com/kongwanbianjinyu/WAM-SSIL.git && cd WAM-SSIL
conda create -n wam-ssil python=3.10 -y && conda activate wam-ssil
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

`deepspeed` is compiled during `pip install`, so `gcc` must be on the `PATH`. Each policy server needs one GPU and
25 GB of GPU memory; we used H100 80 GB GPUs.

**2. VLABench client.** Follow [`benchmarks/vlabench/README.md`](benchmarks/vlabench/README.md), §1. We used
VLABench commit `cf588fe60c0c7282174fe979f5913170cfe69017`.

**3. RoboTwin 2.0 client.** Follow [`benchmarks/robotwin/README.md`](benchmarks/robotwin/README.md), §1. We used
RoboTwin commit `0aeea2d669c0f8516f4d5785f0aa33ba812c14b4` and the versions listed there.

## Checkpoints

```bash
pip install -U huggingface_hub
python reproduce/download_checkpoints.py                  # all six models, ~149 GB
python reproduce/download_checkpoints.py vlabench/ours    # or a single model, ~25 GB
```

Each model lands in `checkpoints/<benchmark>/<model>/` with its weights (video expert, action expert, video
autoencoder and text encoder), the configuration it was trained with, its normalization statistics and its tokenizer.

| Benchmark | `few_action` | `ours` | `all_action` |
|---|---|---|---|
| VLABench | 1,000 video-action demos (20%) | the same 1,000 video-action + 3,800 video-only | 4,800 video-action |
| RoboTwin 2.0 | 1,100 video-action demos (4%: 2 clean and 20 randomized per task) | the same 1,100 video-action + 26,400 video-only | 27,500 video-action |

## Evaluation

Run from the repository root. Each script starts one policy server per GPU, runs the simulators and prints the row
of the table above. The policy acts on the imagined future: the video expert runs one pass from noise, and the
action expert denoises the chunk in 10 steps (`--denoise-mode vla --denoise-steps 10`).

**VLABench** (five tracks; about 5 GPU-hours per track and model on H100):

```bash
export VLABENCH_PATH=/path/to/VLABench
export VLABENCH_PYTHON=/path/to/envs/vlabench/bin/python
for m in few_action ours all_action; do
    bash reproduce/eval_vlabench.sh checkpoints/vlabench/$m results/vlabench/$m [n_gpus]
done
python reproduce/summarize_vlabench.py results/vlabench/ours     # print a finished row again
```

**RoboTwin 2.0** (clean and randomized scenes; 50 to 120 GPU-hours per model on H100 with 3 simulators per GPU):

```bash
export ROBOTWIN_PATH=/path/to/RoboTwin
export ROBOTWIN_PYTHON=/path/to/envs/robotwin/bin/python
for m in few_action ours all_action; do
    bash reproduce/eval_robotwin.sh checkpoints/robotwin/$m results/robotwin/$m [n_gpus] [clients_per_gpu]
done
python reproduce/summarize_robotwin.py results/robotwin/ours/demo_randomized
python reproduce/summarize_robotwin.py --compare results/robotwin/all_action/demo_randomized results/robotwin/ours/demo_randomized
```

Both scripts resume: running the same command again skips the finished tasks.

<details>
<summary><b>Notes on reproducibility</b></summary>

- The evaluation is seeded. Every model sees the same test scenes, so differences between models are paired.
- In `select_mahjong`, MuJoCo occasionally raises a physics exception, and the harness drops that episode. Our runs
  dropped 1 to 10 of its 50 episodes per track, so a reproduction can differ by a few tenths of a point.
- The averages in the table are those of the paper. `summarize_vlabench.py` averages the track values before
  rounding them, so its average can differ from the table in the last digit.
- The randomized test scenes of RoboTwin 2.0 use textures that never appear in training (`eval_mode`).
- Results on other GPU types or drivers can differ slightly because of floating-point non-determinism.

</details>

## Probes

The success rate cannot tell which part of the policy fails, because an episode fails when either part fails.
The two probes measure each part on its own, on windows of demonstrations whose ground-truth (GT) future and
actions are known (Sec. 5.1 of the paper):

<p align="center">
  <img src="figures/probes.png" width="62%" alt="Two diagrams. Future-prediction probe: the video expert turns the current frame and noise into an imagined future, which is compared with the ground-truth future. Action readout probe: the video expert and the action expert receive the current frame and the ground-truth future, and the predicted actions are compared with the ground-truth actions.">
</p>

<p align="center"><em>The two probes (Fig. 4b,c of the paper).</em></p>

- **Future-prediction error** *e*<sub>fp</sub>: the video expert receives the current frame, the instruction and
  pure noise, as at test time. Its one-pass estimate of the future is compared with the GT future in the latent
  space of the video autoencoder, relative to copying the current frame (1 = predicts no change).
- **Action readout error** *e*<sub>ro</sub>: the action expert reads the GT future at a small noise level
  (τ = 0.25) instead of the imagined one. The error is the mean distance in mm between the predicted and the GT
  end-effector positions over the action chunk.

The script also reports the open-loop error *e*<sub>ol</sub>, the readout error with noise in place of the future,
which measures the whole policy.

**Data.** The probes read the VLABench demonstrations (13 GB) and the split of the paper, which ships with this
repository ([`probes/splits/`](probes/splits)): 200 held-out demonstrations, the video-action demonstrations at
each share, and the remaining video-only demonstrations.

```bash
python scripts/download_assets/download_benchmark_data.py --name VLABench --yes   # -> assets/benchmark_data/vlabench
```

**Run.** One GPU with 40 GB of memory; two to three minutes per split once the model is loaded:

```bash
for m in few_action ours all_action; do
    python probes/run_probes.py checkpoints/vlabench/$m --data-dir assets/benchmark_data/vlabench \
        --out results/probes/$m.json
done
```

**Expected output.** The command above probes the 128 held-out windows. Adding `--splits holdout,VO100_all` also
probes windows of *D*<sub>V</sub>, the 3,800 demonstrations that the mixed model sees as videos only, the all-action
model with actions, and the few-action model never:

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th rowspan="2" align="left">Checkpoint</th>
      <th colspan="2" align="center">Held-out</th>
      <th colspan="3" align="center"><i>D</i><sub>V</sub></th>
    </tr>
    <tr>
      <th><i>e</i><sub>fp</sub></th><th><i>e</i><sub>ro</sub> (mm)</th>
      <th><i>e</i><sub>fp</sub></th><th><i>e</i><sub>ro</sub> (mm)</th><th><i>e</i><sub>ol</sub> (mm)</th>
    </tr>
  </thead>
  <tbody align="center">
    <tr>
      <td align="left">Few-action</td><td align="left"><code>few_action</code></td>
      <td>0.270</td><td>9.1</td><td>0.266</td><td>9.9</td><td>29.4</td>
    </tr>
    <tr>
      <td align="left"><b>Mixed (ours)</b></td><td align="left"><code>ours</code></td>
      <td>0.230</td><td>8.4</td><td>0.101</td><td>9.2</td><td>11.8</td>
    </tr>
    <tr>
      <td align="left">All-action</td><td align="left"><code>all_action</code></td>
      <td>0.222</td><td>6.8</td><td>0.102</td><td>6.5</td><td>9.0</td>
    </tr>
  </tbody>
</table>

The mixed model predicts the future about as well as the all-action model, although it never sees the actions of
*D*<sub>V</sub>, and the few-action model predicts it worse on both sets. The readout error of the mixed model
stays close to that of the few-action model. Video-only demonstrations thus improve future prediction and leave
the action readout almost unchanged.

The rows of `ours` and `all_action` are the rows "Mixed, 20%" and "All-action" of Tab. 13 in the paper. The
`few_action` checkpoint is the few-action model of the main results, whereas Tab. 13 probes a one-stage few-action
run (0.277 and 9.0 mm on held-out windows), so its values differ slightly from that row. We obtained the values
above with this repository on an A100 40 GB GPU; another GPU type can change the last digit.

<p align="center">
  <img src="figures/probe_results.png" width="96%" alt="Three line charts against the share of video-action demonstrations. Future-prediction error: the few-action model stays far above the all-action level, the mixed model stays near it. Readout error: both models approach the all-action level by 20%. Remaining gap: at 20%, about a quarter of the future-prediction gap remains and almost none of the readout gap.">
</p>

<p align="center"><em>Both probes on held-out demonstrations across shares (Fig. 5 of the paper).</em></p>

## Changes to OpenWAM

- **Policy on the imagined future** (`--denoise-mode vla`): the video expert predicts the future from noise in one
  pass, and the action expert denoises the action chunk while attending to these features.
- **Training with video-only demonstrations**: mixtures of video-action and video-only sources
  (`configs/dataloader/*cotrain*.yaml`, `robotwin_share.yaml`), in which video-only samples contribute only the
  video loss. Timestep sampling: `openwam/model/architectures/point_mass_sampling.py`.
- **Attention masks** (`openwam/model/architectures/utils/mask_modes.py`): `action_sees_video` (ours) and `isolated`
  (a current-frame policy in the style of Fast-WAM).
- **Evaluation**: per-episode logs with resume for VLABench, one policy per WebSocket connection, and on-demand
  rendering for RoboTwin clients (`OPENWAM_RT_LAZY_OBS=0` turns it off; outcomes are identical).

Every released checkpoint ships the `config.yaml` of its training run. Training starts from the OpenWAM-α
foundation checkpoint of [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) with `scripts/train.sh`; this
release documents inference only.

## Citation

```bibtex
@article{jiang2026world,
  title   = {World Action Models Are Strong Semi-Supervised Imitation Learners},
  author  = {Jiang, Jiachen and Mai, Zheda and Zhu, Huminhao and Yao, Yifei and Zhu, Zhihui},
  journal = {arXiv preprint arXiv:2612.02020},
  year    = {2026}
}
```

## Acknowledgements

This code builds on [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) and its released OpenWAM-α checkpoint.
The benchmarks are [VLABench](https://github.com/OpenMOSS/VLABench) and
[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin). We thank their authors for releasing code, models
and data.

## License

Apache 2.0, as OpenWAM. See [LICENSE](LICENSE).
