#!/usr/bin/env python3
"""Download the checkpoints of the main results from https://huggingface.co/jiachenjiang/video-only-wam.

  python reproduce/download_checkpoints.py                      # all six (~149 GB)
  python reproduce/download_checkpoints.py vlabench/ours        # one model (~25 GB)

Each model lands in checkpoints/<benchmark>/<model>/ and is loaded by scripts/deploy.sh as is.
"""
import argparse

from huggingface_hub import snapshot_download

MODELS = ["vlabench/few_action", "vlabench/ours", "vlabench/all_action",
          "robotwin/few_action", "robotwin/ours", "robotwin/all_action"]

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="*", default=MODELS, help=f"any of {MODELS}")
ap.add_argument("--local-dir", default="checkpoints")
args = ap.parse_args()
for m in args.models:
    assert m in MODELS, f"unknown model {m}; choose from {MODELS}"
snapshot_download("jiachenjiang/video-only-wam", repo_type="model", local_dir=args.local_dir,
                  allow_patterns=[f"{m}/*" for m in args.models] + [f"{m}/**" for m in args.models])
print("done:", ", ".join(f"{args.local_dir}/{m}" for m in args.models))
