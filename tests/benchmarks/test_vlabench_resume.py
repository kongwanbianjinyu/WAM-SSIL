"""Resumable VLABench evaluation: ``run_task_resumable`` in benchmarks/vlabench/single_eval.py.

A MuJoCo SIGABRT kills the eval process without unwinding. These tests replay the
per-episode log such a crash leaves behind and check that a rerun skips finished
episodes, retries the one that crashed, and gives up on an episode that keeps
crashing -- without touching VLABench or MuJoCo.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_SE_PATH = Path(
    os.environ.get(
        "VLABENCH_SINGLE_EVAL",
        Path(__file__).resolve().parents[2] / "benchmarks" / "vlabench" / "single_eval.py",
    )
)


def _load_single_eval():
    # single_eval imports the websocket policy client at module level; the resume
    # logic under test needs none of it.
    stub = types.ModuleType("openwam2vlabench_interface")
    stub.OpenWAMVLABenchPolicy = object
    sys.modules.setdefault("openwam2vlabench_interface", stub)
    spec = importlib.util.spec_from_file_location("vlabench_single_eval", _SE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


se = _load_single_eval()


def _info(i, success):
    # numpy scalars, as VLABench's env metrics return them
    return {
        "task": "t",
        "success": success,
        "consumed_step": 10 + i,
        "intention_score": np.float32(0.5),
        "progress_score": np.float64(1.0 if success else 0.2),
    }


class Recorder:
    """Stand-in for one VLABench rollout: records which episodes were run."""

    def __init__(self, outcomes=None):
        self.outcomes = outcomes or {}
        self.calls = []

    def __call__(self, i):
        self.calls.append(i)
        outcome = self.outcomes.get(i, True)
        if isinstance(outcome, BaseException):
            raise outcome
        return _info(i, outcome)


def _log_left_by_crash(log, *, budget, done_upto, crashed_at=None, n_starts=1):
    """The log a SIGABRT leaves: episodes < done_upto finished, ``crashed_at`` started n_starts times."""
    se._append_event(log, {"event": "header", "task": "t", "budget": budget, "resume_key": None})
    for i in range(done_upto):
        se._append_event(log, {"event": "start", "episode": i})
        se._append_event(log, {"event": "done", "episode": i, "info": _info(i, True)})
    if crashed_at is not None:
        for _ in range(n_starts):
            se._append_event(log, {"event": "start", "episode": crashed_at})


def test_fresh_run_logs_every_episode(tmp_path):
    log = tmp_path / "t" / se.EPISODE_LOG
    rec = Recorder({1: False})
    infos, dropped = se.run_task_resumable("t", 3, rec, log)
    assert rec.calls == [0, 1, 2] and dropped == {}
    assert [x["success"] for x in infos] == [True, False, True]
    header, done, starts, _ = se._read_episode_log(log)
    assert header["budget"] == 3 and sorted(done) == [0, 1, 2]
    assert all(starts[i] == 1 for i in range(3))
    # numpy scalars survive the round trip as plain floats
    assert done[0]["intention_score"] == 0.5 and done[1]["progress_score"] == 0.2


def test_resume_after_crash_skips_finished_episodes(tmp_path):
    log = tmp_path / se.EPISODE_LOG
    _log_left_by_crash(log, budget=5, done_upto=2, crashed_at=2)
    rec = Recorder()
    infos, dropped = se.run_task_resumable("t", 5, rec, log)
    assert rec.calls == [2, 3, 4]  # episodes 0 and 1 are not re-run
    assert len(infos) == 5 and dropped == {}
    assert se._read_episode_log(log)[2][2] == 2  # episode 2 was started twice


def test_episode_that_keeps_crashing_is_dropped_not_retried_forever(tmp_path):
    log = tmp_path / se.EPISODE_LOG
    _log_left_by_crash(log, budget=5, done_upto=2, crashed_at=2, n_starts=3)
    rec = Recorder()
    infos, dropped = se.run_task_resumable("t", 5, rec, log, max_starts=3)
    assert rec.calls == [3, 4] and list(dropped) == [2] and len(infos) == 4
    # a further rerun neither resurrects nor re-runs anything
    rec2 = Recorder()
    infos2, dropped2 = se.run_task_resumable("t", 5, rec2, log, max_starts=3)
    assert rec2.calls == [] and list(dropped2) == [2] and len(infos2) == 4


def test_python_exception_drops_the_episode_like_upstream(tmp_path):
    rec = Recorder({1: RuntimeError("unstable scene")})
    infos, dropped = se.run_task_resumable("t", 3, rec, tmp_path / se.EPISODE_LOG)
    assert rec.calls == [0, 1, 2] and "unstable scene" in dropped[1] and len(infos) == 2


def test_torn_last_line_neither_counts_nor_swallows_the_next_event(tmp_path):
    log = tmp_path / se.EPISODE_LOG
    _log_left_by_crash(log, budget=5, done_upto=1)
    with open(log, "a") as fh:
        fh.write('{"event": "done", "episode": 1, "inf')  # died mid-write
    rec = Recorder()
    se.run_task_resumable("t", 5, rec, log)
    assert rec.calls == [1, 2, 3, 4]
    _, done, starts, _ = se._read_episode_log(log)
    assert sorted(done) == [0, 1, 2, 3, 4] and starts[1] == 1


def test_refuses_to_resume_a_different_evaluation(tmp_path):
    log = tmp_path / se.EPISODE_LOG
    se.run_task_resumable("t", 2, Recorder(), log, resume_key="ckpt-A")
    with pytest.raises(SystemExit) as exc:
        se.run_task_resumable("t", 2, Recorder(), log, resume_key="ckpt-B")
    assert exc.value.code == se.EXIT_FATAL


def test_progress_counts_done_and_dropped(tmp_path):
    seen = []
    se.run_task_resumable("t", 3, Recorder({1: RuntimeError("x")}), tmp_path / se.EPISODE_LOG, on_progress=seen.append)
    assert seen == [1, 2, 3]


def test_log_lines_are_json(tmp_path):
    log = tmp_path / se.EPISODE_LOG
    se.run_task_resumable("t", 2, Recorder(), log)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["event"] for e in events] == ["header", "start", "done", "start", "done"]
