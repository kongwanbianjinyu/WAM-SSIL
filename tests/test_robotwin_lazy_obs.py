"""RoboTwin client: images are rendered and sent only for the steps on which the server runs inference."""

import types

import numpy as np

import benchmarks.robotwin.openwam2robotwin_interface as oi


class _FakeWS:
    """Server double: 3-action chunks, reports queue_remaining like openwam.deploy.server."""

    def __init__(self):
        self.queue, self.payloads = [], []

    def predict(self, payload):
        self.payloads.append(payload)
        if not self.queue:
            assert payload["images"], "inference needs images"
            self.queue = [0.0, 1.0, 2.0]
        a = self.queue.pop(0)
        return {"action": [a] * 20, "queue_remaining": len(self.queue)}

    def reset(self):
        self.queue = []
        return {"type": oi.transport.RESET_ACK}


class _FakeEnv:
    def __init__(self):
        self.renders = 0
        self.now_obs = {}
        self.take_action_cnt, self.step_lim, self.eval_success = 0, 7, False

    def get_obs(self):
        self.renders += 1
        img = np.zeros((4, 4, 3), np.uint8)
        obs = {"observation": {c: {"rgb": img} for c in ("head_camera", "left_camera", "right_camera")},
               "endpose": {"left_endpose": [0.0] * 7, "right_endpose": [0.0] * 7, "left_gripper": 1.0, "right_gripper": 1.0}}
        self.now_obs = obs
        return obs

    def get_instruction(self):
        return "do it"

    def take_action(self, action, action_type="ee"):
        self.take_action_cnt += 1


def _model(monkeypatch, lazy=True):
    m = oi.ModelClient.__new__(oi.ModelClient)
    m._send_state, m._state_dim, m._action_indices, m._action_type = False, None, None, "ee"
    m._task_description, m._debug, m._episode, m._step = "", False, -1, 0
    m._lazy_obs, m._fresh_obs_needed, m._in_episode = lazy, True, False
    m._client = _FakeWS()
    monkeypatch.setattr(oi.action_conversion, "eef20d_to_ee16d", lambda a: a[:16])
    return m


def _rollout(env, m):
    oi.reset_model(m)
    while env.take_action_cnt < env.step_lim:
        obs = env.get_obs()
        oi.eval(env, m, obs)


def test_lazy_obs_renders_once_per_chunk(monkeypatch):
    env, m = _FakeEnv(), _model(monkeypatch)
    _rollout(env, m)
    # 7 steps with 3-action chunks: inference at steps 1, 4, 7 -> 3 renders (the first via the original get_obs)
    assert env.renders == 3
    sent = [bool(p["images"]) for p in m._client.payloads]
    assert sent == [True, False, False, True, False, False, True]
    assert m._in_episode is False


def test_without_lazy_obs_every_step_renders(monkeypatch):
    env, m = _FakeEnv(), _model(monkeypatch, lazy=False)
    _rollout(env, m)
    assert env.renders == 7 and all(p["images"] for p in m._client.payloads)
