#!/usr/bin/env python
"""Generate VLABench expert demos and record them in the training data's format.

The recording is collect_rollouts.py's (same cameras, AV1 encoding, ``state`` / ``actions``
conventions), but the actions come from VLABench's scripted expert -- the skill sequence that
``scripts/trajectory_generation.py`` runs, which is how VLABench's LeRobot release was made -- instead
of a policy server. Layouts come from seeded ``random_init`` (numpy and ``random`` seeded per episode),
so they never coincide with the frozen ``evaluation_tracks`` configs.

``--appearance`` picks the background and textures:

* ``default``   the training distribution (VLABench's default scene, as in Track 1).
* ``texture_t`` the appearance of Track 6 (unseen texture), sampled the way its configs were:
  ``studyroom_0`` at one of its candidate positions turned by a uniformly random yaw, a random floor
  texture (``floor0..floor12``) and a random table material. Objects and layouts are drawn as in training.

Per episode, ``<save_dir>/<task>/s<seed>/`` holds the three mp4s, ``steps.npz`` (state, actions) and
``meta.json`` (written last; it marks the episode done). A failed expert episode keeps only its
``meta.json`` (``success: false``), so a restart skips it; an episode that crashed the simulator is
recorded the same way on the next start. ``tools/rollouts_to_lerobot.py`` (openwam-hpc) packs the
successes into a LeRobot v3 dataset the training reader consumes unchanged.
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

from collect_rollouts import CAMERAS, GRIPPER_OPEN_WIDTH_THRESHOLD, state7, write_av1  # noqa: E402

# Track 6's scene, as its 500 configs show it: studyroom_0, yaw uniform in [-pi, pi], position = the
# yaw applied to one of the scene's candidate positions (no extra offset), floor texture redrawn.
TEXTURE_T_SCENE = {
    "name": "studyroom_0",
    "use_default_scene": False,
    "randomness": {"texture": True, "quat": [0.0, 0.0, 1.0], "pos": [0.0, 0.0, 0.0]},
}


def apply_appearance(appearance: str) -> None:
    """Patch scene / table construction for every env built after this call."""
    if appearance == "default":
        return
    if appearance != "texture_t":
        raise SystemExit(f"unknown --appearance {appearance!r}")
    from VLABench.tasks.dm_task import LM4ManipBaseTask

    orig_scene = LM4ManipBaseTask.load_scene_from_config
    orig_entity = LM4ManipBaseTask.load_entity_from_config

    def load_scene_from_config(self, config):
        return orig_scene(self, json.loads(json.dumps(TEXTURE_T_SCENE)))

    def load_entity_from_config(self, config, parent_node=None):
        if isinstance(config, dict) and config.get("class") == "Table":
            config = {k: v for k, v in config.items() if k != "materials"}
            config["randomness"] = {"texture": True}   # Table.set_texture draws from its MATERIALS
        return orig_entity(self, config, parent_node=parent_node)

    LM4ManipBaseTask.load_scene_from_config = load_scene_from_config
    LM4ManipBaseTask.load_entity_from_config = load_entity_from_config


class _LazyObservation(dict):
    """The recorded fields up front; anything else (e.g. the point cloud a grasp planner reads) is
    filled in from the stock observation the first time it is asked for."""

    def __init__(self, base, full):
        super().__init__(base)
        self._full = full

    def __missing__(self, key):
        full = self._full()
        for k, v in full.items():
            if k not in self:
                self[k] = v
        return dict.__getitem__(self, key)


def use_rgb_only_observations(env) -> None:
    """The skills call env.get_observation() after every waypoint; render only what is recorded.

    The stock observation also renders depth and segmentation for every camera and builds point
    clouds. Most of it is never read; the few skills that plan from the point cloud still get it.
    """
    recorded = {idx for _, idx in CAMERAS}
    stock = env.get_observation

    def get_observation(require_pcd=True):
        rgb = [env.render(camera_id=cam, **env.render_options) if cam in recorded else None
               for cam in range(env.physics.model.ncam)]
        return _LazyObservation({"rgb": rgb, "ee_state": env.robot.get_ee_state(env.physics),
                                 "q_state": np.array(env.robot.get_qpos(env.physics))},
                                lambda: stock(require_pcd=require_pcd))

    env.get_observation = get_observation


def action7_from_waypoint(waypoint, robot_base) -> np.ndarray:
    """VLABench's converter: waypoint [pos, euler, finger widths] -> [pos - base, euler, 1 if open]."""
    wp = np.asarray(waypoint, np.float64).reshape(-1)
    is_open = wp[-1] > GRIPPER_OPEN_WIDTH_THRESHOLD
    return np.concatenate([wp[0:3] - robot_base, wp[3:6], [1.0 if is_open else 0.0]]).astype(np.float32)


def write_meta(out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, out_dir / "meta.json")


def appearance_of(episode_config: dict) -> dict:
    task_cfg = episode_config.get("task", {})
    scene = task_cfg.get("scene", {}) or {}
    tables = [c.get("materials") for c in task_cfg.get("components", []) if c.get("class") == "Table"]
    return {"scene": scene.get("name"), "floor": (scene.get("floor_textures") or [None])[0],
            "scene_position": scene.get("position"), "scene_orientation": scene.get("orientation"), "table": tables}


def expert_episode(task: str, seed: int, out_dir: Path, *, appearance: str, max_frames: int, collector: str) -> dict:
    from VLABench.envs import load_env

    np.random.seed(seed)
    random.seed(seed)
    t0 = time.time()
    env = load_env(task, random_init=True)
    env.reset()
    use_rgb_only_observations(env)
    base = np.asarray(env.get_robot_frame_position(), np.float64).reshape(-1)
    instruction = env.task.get_instruction()
    look = appearance_of(env.save())
    observations, waypoints = [], []
    task_success, failed_skill = False, None
    skills = env.get_expert_skill_sequence()
    if skills is None:
        raise SystemExit(f"{task} has no expert skill sequence")
    for k, skill in enumerate(skills):
        obs, wps, stage_success, task_success = skill(env)
        observations.extend(obs or [])
        waypoints.extend(wps or [])
        if task_success:
            break
        if not stage_success and failed_skill is None:
            failed_skill = k
        if len(observations) > max_frames:
            break
    env.close()
    assert len(observations) == len(waypoints), (len(observations), len(waypoints))
    meta = {
        "task": task, "seed": int(seed), "instruction": str(instruction[0] if isinstance(instruction, (list, tuple)) else instruction),
        "length": len(observations), "success": bool(task_success and 0 < len(observations) <= max_frames),
        "failed_skill": failed_skill, "appearance": appearance, "look": look, "robot_base": base.tolist(),
        "collector": collector, "source": "vlabench_expert",
    }
    if meta["success"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for key, idx in CAMERAS:
            write_av1(out_dir / f"{key}.mp4", [np.asarray(o["rgb"][idx], dtype=np.uint8) for o in observations])
        np.savez(out_dir / "steps.npz",
                 state=np.stack([state7(o["ee_state"], base) for o in observations]),
                 actions=np.stack([action7_from_waypoint(w, base) for w in waypoints]))
    meta["seconds"] = round(time.time() - t0, 1)
    write_meta(out_dir, meta)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--n-success", type=int, required=True, help="stop once this worker has this many successful episodes")
    ap.add_argument("--seed-base", type=int, required=True)
    ap.add_argument("--seed-stride", type=int, default=1, help="worker w of W: seed-base = BASE + w, stride = W")
    ap.add_argument("--max-tries", type=int, default=0, help="give up after this many seeds (default 8 x n-success)")
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--appearance", default="texture_t", choices=["default", "texture_t"])
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--collector", required=True, help="label stored with every episode, e.g. expert-texture_t")
    args = ap.parse_args()
    if not Path(os.environ.get("VLABENCH_ROOT", "")).is_dir():
        raise SystemExit("VLABENCH_ROOT must point at the VLABench package dir")

    import VLABench.robots  # noqa: F401
    import VLABench.tasks  # noqa: F401

    apply_appearance(args.appearance)
    save = Path(args.save_dir) / args.task
    save.mkdir(parents=True, exist_ok=True)
    max_tries = args.max_tries or 8 * args.n_success
    n_ok = n_try = 0
    for k in range(max_tries):
        seed = args.seed_base + k * args.seed_stride
        out = save / f"s{seed}"
        n_try += 1
        if (out / "meta.json").is_file():
            n_ok += bool(json.loads((out / "meta.json").read_text())["success"])
        elif (out / ".started").is_file():   # the simulator died inside this episode last time
            write_meta(out, {"task": args.task, "seed": seed, "success": False, "crashed": True, "collector": args.collector})
        else:
            out.mkdir(parents=True, exist_ok=True)
            (out / ".started").touch()
            meta = expert_episode(args.task, seed, out, appearance=args.appearance, max_frames=args.max_frames, collector=args.collector)
            n_ok += meta["success"]
            print(f"[expert] {args.task} seed {seed}: success={meta['success']} len={meta['length']} "
                  f"scene={meta['look']['scene']} floor={meta['look']['floor']} ({meta['seconds']}s) [{n_ok}/{args.n_success}]", flush=True)
        if n_ok >= args.n_success:
            break
    print(f"[expert] {args.task}: {n_ok} successes in {n_try} seeds (base {args.seed_base}, stride {args.seed_stride})", flush=True)
    if n_ok < args.n_success:
        sys.exit(2)


if __name__ == "__main__":
    main()
