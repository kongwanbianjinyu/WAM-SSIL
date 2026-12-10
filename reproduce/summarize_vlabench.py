#!/usr/bin/env python3
"""Print the VLABench row of the main results (Tab. 7 of the paper) for one results directory
written by reproduce/eval_vlabench.sh."""
import json
from decimal import ROUND_HALF_UP, Decimal
import os
import sys

r1 = lambda x: Decimal(repr(round(x, 6))).quantize(Decimal("0.1"), ROUND_HALF_UP)  # as in the paper

TRACKS = [("track_1_in_distribution", "In-dist."), ("track_2_cross_category", "Category"),
          ("track_3_common_sense", "Common."), ("track_4_semantic_instruction", "Instr."),
          ("track_6_unseen_texture", "Texture")]
root = sys.argv[1]
vals = []
for track, name in TRACKS:
    f = os.path.join(root, track, "combined_results.json")
    if not os.path.exists(f):
        print(f"{name:9s}  (missing {f})"); continue
    d = json.load(open(f))[track]
    vals.append(100 * d["__mean__"]["success_rate"])
    n = sum(v.get("n_episodes", 0) for k, v in d.items() if k != "__mean__")
    print(f"{name:9s} {r1(vals[-1]):>5}   ({n} episodes)")
if len(vals) == len(TRACKS):
    print(f"{'Avg.':9s} {r1(sum(vals) / len(vals)):>5}")
