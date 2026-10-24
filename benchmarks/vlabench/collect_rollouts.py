#!/usr/bin/env python
"""Collect policy rollouts on VLABench and record them in the training data's format.

Runs inside the VLABench environment against a running OpenWAM policy server,
like ``single_eval.py``. Each episode is one closed-loop rollout from a SEEDED
random initial state (``load_env(..., random_init=True)`` after seeding numpy
and ``random``, exactly as ``Evaluator.evaluate_single_episode`` does for
seeded episodes), so rollout scenes never coincide with the frozen
``evaluation_tracks`` configs.

The control loop is ``Evaluator.evaluate_single_episode`` line for line; the
only addition is that every step records what the converter of VLABench's
LeRobot release recorded, in the same conventions (see
``openwam/dataloader/vlabench.py``):

* ``state``   ``[ee_pos - robot_base (3), euler_xyz(ee_quat) (3), open_state (1)]``
  -- ``open_state`` verbatim from ``robot.get_ee_open_state()`` (1 = CLOSED on
  the Franka, the upstream polarity bug the dataset carries too);
* ``actions`` ``[target_pos - robot_base (3), target_euler (3), 1 if the
  commanded fingers are open else 0]`` -- the command the policy issued;
* ``image`` / ``second_image`` / ``wrist_image`` = ``obs["rgb"][2]`` / ``[0]`` /
  ``[3]``, 480x480, encoded like the LeRobot release (AV1, crf 30, keyframe
  every 2 frames, 10 fps).

Per episode, ``<save_dir>/<task>/s<seed>/`` holds the three mp4s, ``steps.npz``
(state, actions) and ``meta.json`` (written last; its presence marks the
episode complete). Outcomes (success / progress / intention) come from the
simulator's own checker, as in evaluation. ``tools/rollouts_to_lerobot.py``
(openwam-hpc) packs a collection into a LeRobot v3 dataset the training reader
consumes unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
os.environ.setdefault("MUJOCO_GL", "egl")

from openwam2vlabench_interface import OpenWAMVLABenchPolicy  # noqa: E402
from single_eval import (  # noqa: E402
    EXIT_FATAL,
    _load_config,
    _max_episode_length,
    patch_intention_score_keyerror,
    run_task_resumable,
)

# obs["rgb"] index -> dataset video key (openwam2vlabench_interface.py, policy_config.yml)
CAMERAS = (("image", 2), ("second_image", 0), ("wrist_image", 3))
FPS = 10
GRIPPER_OPEN_WIDTH_THRESHOLD = 0.03  # the converter's "> 0.03 -> 1 (open)" on the commanded finger width


def write_av1(path: Path, frames, fps: int = FPS) -> None:
    """Encode RGB frames the way LeRobot's encoder wrote the release (libsvtav1, g=2, crf=30, yuv420p)."""
    import av
    from fractions import Fraction

    tmp = path.with_suffix(".tmp.mp4")
    container = av.open(str(tmp), mode="w")
    stream = container.add_stream("libsvtav1", rate=fps)
    h, w = frames[0].shape[:2]
    stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
    stream.time_base = Fraction(1, fps * 1024)
    stream.options = {"g": "2", "crf": "30", "preset": "8"}
    for i, rgb in enumerate(frames):
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        frame.pts = i * 1024
        frame.time_base = stream.time_base
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    os.replace(tmp, path)


def state7(ee_state, robot_base) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    ee = np.asarray(ee_state, np.float64).reshape(-1)
    quat_xyzw = [ee[4], ee[5], ee[6], ee[3]]  # ee_state carries wxyz
    euler = Rotation.from_quat(quat_xyzw).as_euler("xyz")
    return np.concatenate([ee[0:3] - robot_base, euler, [ee[7]]]).astype(np.float32)


def action7(pos, euler, gripper_state, robot_base) -> np.ndarray:
    is_open = float(np.asarray(gripper_state, np.float64).reshape(-1)[0]) > GRIPPER_OPEN_WIDTH_THRESHOLD
    return np.concatenate([np.asarray(pos, np.float64) - robot_base, np.asarray(euler, np.float64), [1.0 if is_open else 0.0]]).astype(np.float32)


def rollout_and_record(evaluator, policy, task: str, seed: int, out_dir: Path, *, max_episode_length: int, collector: str) -> dict:
    """``Evaluator.evaluate_single_episode`` (seeded branch) plus recording."""
    from VLABench.envs import load_env
    from VLABench.utils.utils import euler_to_quaternion, quaternion_to_euler

    np.random.seed(seed)
    random.seed(seed)
    env = load_env(task, random_init=True, eval=evaluator.eval_unseen, run_mode="eval")
    env.reset()
    policy.reset()
    success = False
    frames = {key: [] for key, _ in CAMERAS}
    states, actions = [], []
    last_action = None
    i = 0
    robot_frame = env.get_robot_frame_position()
    base = np.asarray(robot_frame, np.float64).reshape(-1)
    instruction = None
    t0 = time.time()
    while i < max_episode_length:
        observation = env.get_observation(require_pcd=False)
        observation["instruction"] = env.task.get_instruction()
        instruction = instruction or observation["instruction"]
        ee_state = observation["ee_state"]
        observation["robot_frame"] = robot_frame
        if last_action is None:
            last_action = np.concatenate([ee_state[:3], quaternion_to_euler(ee_state[3:7])])
        observation["last_action"] = last_action
        for key, idx in CAMERAS:
            frames[key].append(np.asarray(observation["rgb"][idx], dtype=np.uint8).copy())
        states.append(state7(ee_state, base))
        pos, euler, gripper_state = policy.predict(observation, unnorm_key="primitive", max_episode_length=max_episode_length)
        actions.append(action7(pos, euler, gripper_state, base))
        last_action = np.concatenate([pos, euler])
        quat = euler_to_quaternion(*euler)
        _, action = env.robot.get_qpos_from_ee_pos(physics=env.physics, pos=pos, quat=quat)
        action = np.concatenate([action, gripper_state])
        for _ in range(evaluator.max_substeps):
            timestep = env.step(action)
            if timestep.last():
                success = True
                break
            current_qpos = np.array(env.task.robot.get_qpos(env.physics)).reshape(-1)
            if np.max(current_qpos - np.array(action)[:7]) < evaluator.tolerance and np.min(current_qpos - np.array(action)[:7]) > -evaluator.tolerance:
                break
        if success:
            break
        i += 1
    intention_score = env.get_intention_score(threshold=evaluator.intention_score_threshold)
    progress_score = env.get_task_progress()
    env.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    for key, _ in CAMERAS:
        write_av1(out_dir / f"{key}.mp4", frames[key])
    np.savez(out_dir / "steps.npz", state=np.stack(states), actions=np.stack(actions))
    meta = {
        "task": task, "seed": int(seed), "instruction": str(instruction), "length": len(states),
        "success": bool(success), "consumed_step": int(i), "max_episode_length": int(max_episode_length),
        "progress_score": float(progress_score), "intention_score": float(intention_score),
        "robot_base": base.tolist(), "collector": collector, "seconds": round(time.time() - t0, 1),
    }
    tmp = out_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, out_dir / "meta.json")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="policy_config.yml (server connection, camera map, gripper)")
    ap.add_argument("--task", required=True)
    ap.add_argument("--n-episodes", type=int, default=50)
    ap.add_argument("--seed-base", type=int, required=True,
                    help="episode i uses seed seed_base + i; keep rollout, gate and any other seeded pool disjoint")
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--collector", required=True, help="label stored with every episode, e.g. S100-vla-r1")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    cfg = _load_config(Path(args.config))
    if args.host is not None:
        cfg["host"] = args.host
    if args.port is not None:
        cfg["port"] = args.port
    if not Path(os.environ.get("VLABENCH_ROOT", "")).is_dir():
        raise SystemExit("VLABENCH_ROOT must point at the VLABench package dir (collect_rollouts.sh sets it)")

    import VLABench.robots  # noqa: F401
    import VLABench.tasks  # noqa: F401
    from VLABench.envs.dm_env import LM4ManipDMEnv
    from VLABench.evaluation.evaluator import Evaluator

    patch_intention_score_keyerror(LM4ManipDMEnv)
    evaluator = Evaluator(tasks=[args.task], n_episodes=args.n_episodes, episode_config=None, max_substeps=1,
                          save_dir=None, visulization=False, metrics=["success_rate"])
    max_len = _max_episode_length(evaluator, args.task)
    save = Path(args.save_dir) / args.task
    save.mkdir(parents=True, exist_ok=True)
    print(f"[collect] task={args.task} n={args.n_episodes} seeds={args.seed_base}..{args.seed_base + args.n_episodes - 1} "
          f"max_len={max_len} server=ws://{cfg.get('host')}:{cfg.get('port')} -> {save}", flush=True)

    policy = OpenWAMVLABenchPolicy(
        host=cfg.get("host", "127.0.0.1"), port=int(cfg.get("port", 8848)), request_timeout=int(cfg.get("request_timeout", 300)),
        head_camera_index=int(cfg.get("head_camera_index", 2)), left_wrist_camera_index=cfg.get("left_wrist_camera_index", 3),
        right_wrist_camera_index=cfg.get("right_wrist_camera_index", 0), send_state=bool(cfg.get("send_state", True)),
        state_dim=cfg.get("state_dim", 10), action_dim=int(cfg.get("action_dim", 10)),
        gripper_open_threshold=float(cfg.get("gripper_open_threshold", 0.5)), gripper_open_width=float(cfg.get("gripper_open_width", 0.04)),
        robot_base_fallback=tuple(cfg.get("robot_base_fallback", (0.0, -0.4, 0.78))),
    )
    resume_key = f"{os.environ.get('VLABENCH_RESUME_KEY', '')}|collect|{args.collector}|{args.seed_base}"

    def run_episode(i):
        seed = args.seed_base + i
        out = save / f"s{seed}"
        if (out / "meta.json").is_file():   # finished before a crash that lost the log line
            return json.loads((out / "meta.json").read_text())
        meta = rollout_and_record(evaluator, policy, args.task, seed, out, max_episode_length=max_len, collector=args.collector)
        print(f"[collect] {args.task} seed {seed}: success={meta['success']} len={meta['length']} ({meta['seconds']}s)", flush=True)
        return meta

    try:
        infos, dropped = run_task_resumable(args.task, args.n_episodes, run_episode, save / "episodes.jsonl",
                                            resume_key=resume_key, max_starts=int(os.environ.get("VLABENCH_MAX_EPISODE_STARTS", "3")))
    finally:
        policy.close()
    n_ok = sum(bool(m["success"]) for m in infos)
    summary = {"task": args.task, "collector": args.collector, "n_episodes": len(infos), "n_success": n_ok,
               "n_dropped": len(dropped), "dropped": {int(k): v for k, v in dropped.items()}}
    (save / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[collect] {args.task}: {n_ok}/{len(infos)} successes, {len(dropped)} dropped", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
