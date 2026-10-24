"""PolicyServer keeps one receding-horizon policy per WebSocket connection."""

import types

import numpy as np

import openwam.deploy.policy as policy_mod
from openwam.deploy.server import PolicyServer


class _FakePolicy:
    made = 0

    def __init__(self, engine, cfg, execution_config=None):
        _FakePolicy.made += 1
        self.queue = []
        self.resets = 0
        self._async = False

    def predict_action(self, obs):
        if not self.queue:
            self.queue = list(range(3))  # a fresh 3-step chunk
        return np.array([float(self.queue.pop(0))])

    def actions_remaining(self):
        return len(self.queue)

    def reset(self):
        self.resets += 1
        self.queue = []

    def shutdown(self):
        pass


def _server(monkeypatch):
    monkeypatch.setattr(policy_mod, "WAMPolicy", _FakePolicy)
    srv = PolicyServer(engine=types.SimpleNamespace(), cfg=types.SimpleNamespace())
    srv._obs_preprocessor = types.SimpleNamespace(preprocess=lambda o: o)
    srv._init_policy = types.MethodType(lambda self: setattr(self, "_policy", self._policy or _FakePolicy(None, None)), srv)
    return srv


def test_connections_do_not_share_action_queues(monkeypatch):
    srv = _server(monkeypatch)
    a1 = srv.predict({}, conn="a")["action"]
    b1 = srv.predict({}, conn="b")["action"]
    a2 = srv.predict({}, conn="a")["action"]
    assert a1 == [0.0] and b1 == [0.0] and a2 == [1.0]  # b's request did not consume a's chunk
    srv.reset("b")
    assert srv._conn_policies["b"].resets == 1 and srv._conn_policies["a"].resets == 0
    assert srv.predict({}, conn="a")["action"] == [2.0]
    # the connection-less path keeps using the shared default policy
    assert srv.predict({})["action"] == [0.0]
    assert srv._policy not in srv._conn_policies.values()


def test_buffered_steps_skip_preprocessing_and_report_the_queue(monkeypatch):
    srv = _server(monkeypatch)
    seen = []
    srv._obs_preprocessor = types.SimpleNamespace(preprocess=lambda o: seen.append(o) or o)
    replies = [srv.predict({"i": i}, conn="a") for i in range(4)]
    # inference on requests 0 and 3 (3-step chunks); requests 1 and 2 pop buffered actions unread
    assert [r["queue_remaining"] for r in replies] == [2, 1, 0, 2]
    assert [o["i"] for o in seen] == [0, 3]
    assert [r["action"] for r in replies] == [[0.0], [1.0], [2.0], [0.0]]
