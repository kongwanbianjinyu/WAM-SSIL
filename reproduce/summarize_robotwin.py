#!/usr/bin/env python3
"""Summarize RoboTwin evaluations written by reproduce/eval_robotwin.sh, and compare models.

  robotwin_summary.py <eval_dir>                      per-task success, per-episode outcomes -> summary.json
  robotwin_summary.py --compare <dir_a> <dir_b> ...   paired difference of each model vs the first

<eval_dir> = <results dir>/<demo_clean|demo_randomized>. RoboTwin prints one line per
episode, "Success rate: <successes>/<episodes> => <pct>%, current seed: <seed>", so the outcome of
episode k is the change of the success count, and the seed names the scene. Every model sees the
same seeds (seed 0 -> scenes from 100000, kept only if the expert solves them), so outcomes pair
by (task, seed).
"""
import glob
import json
import math
import os
import re
import sys

LINE = re.compile(r"Success rate:\s*(\d+)/(\d+)\s*=>\s*([\d.]+)%,\s*current seed:\s*(\d+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_log(path):
    eps, prev = [], 0
    with open(path, errors="replace") as f:
        for raw in f:
            m = LINE.search(ANSI.sub("", raw))
            if not m:
                continue
            suc, n, seed = int(m.group(1)), int(m.group(2)), int(m.group(4))
            if n != len(eps) + 1:  # a restarted task: keep the newest run only
                eps, prev = [], 0
                if n != 1:
                    continue
            eps.append({"seed": seed, "success": int(suc - prev)})
            prev = suc
    return eps


def summarize(eval_dir, quiet=False):
    tasks = {}
    for log in sorted(glob.glob(os.path.join(eval_dir, "logs", "*.log"))):
        task = os.path.basename(log)[: -len(".log")]
        eps = parse_log(log)
        if eps:
            tasks[task] = {
                "n": len(eps),
                "success": sum(e["success"] for e in eps),
                "sr": 100.0 * sum(e["success"] for e in eps) / len(eps),
                "done": os.path.exists(os.path.join(eval_dir, "done", task)),
                "episodes": eps,
            }
    srs = [t["sr"] for t in tasks.values()]
    out = {
        "eval_dir": eval_dir,
        "n_tasks": len(tasks),
        "n_done": sum(t["done"] for t in tasks.values()),
        "n_episodes": sum(t["n"] for t in tasks.values()),
        "mean_task_sr": (sum(srs) / len(srs)) if srs else None,
        "tasks": tasks,
    }
    if not quiet:
        for k, t in tasks.items():
            print(f"  {k:28s} {t['success']:3d}/{t['n']:3d} = {t['sr']:5.1f}%{'' if t['done'] else '  (running)'}")
        if srs:
            print(f"{eval_dir}: {out['n_done']}/{len(tasks)} tasks done, {out['n_episodes']} episodes, mean task SR {out['mean_task_sr']:.1f}%")
    with open(os.path.join(eval_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def compare(dirs):
    runs = [summarize(d, quiet=True) for d in dirs]
    ref = runs[0]
    print(f"reference: {dirs[0]}  ({ref['n_episodes']} episodes, mean task SR {ref['mean_task_sr']:.1f}%)")
    for d, r in zip(dirs[1:], runs[1:]):
        common = sorted(set(ref["tasks"]) & set(r["tasks"]))
        diffs, task_diffs = [], []
        for t in common:
            a = {e["seed"]: e["success"] for e in ref["tasks"][t]["episodes"]}
            b = {e["seed"]: e["success"] for e in r["tasks"][t]["episodes"]}
            seeds = sorted(set(a) & set(b))
            if not seeds:
                continue
            dd = [b[s] - a[s] for s in seeds]
            diffs += dd
            task_diffs.append(100.0 * sum(dd) / len(dd))
        if not diffs:
            print(f"{d}: no paired episodes")
            continue
        n = len(diffs)
        m = sum(diffs) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / max(1, n - 1))
        se = sd / math.sqrt(n)
        wins, losses = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
        # two-sided sign test on the discordant pairs
        k, nn = min(wins, losses), wins + losses
        p = min(1.0, 2 * sum(math.comb(nn, i) for i in range(k + 1)) / 2 ** nn) if nn else 1.0
        print(f"{d}: {len(common)} tasks, {n} paired episodes: {100*m:+.1f} pts "
              f"(95% CI {100*(m-1.96*se):+.1f}..{100*(m+1.96*se):+.1f}), wins/losses {wins}/{losses}, sign p={p:.3g}; "
              f"mean of per-task diffs {sum(task_diffs)/len(task_diffs):+.1f}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--compare":
        compare(sys.argv[2:])
    elif len(sys.argv) == 2:
        summarize(sys.argv[1])
    else:
        print(__doc__)
        sys.exit(1)
