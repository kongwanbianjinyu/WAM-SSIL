#!/usr/bin/env bash
# Evaluate one checkpoint on the five VLABench tracks of the main results (Tab. 7 of the paper):
# Tracks 1, 2, 3, 4 and 6 with 50 episodes per task.
#   VLABENCH_PATH=/path/to/VLABench VLABENCH_PYTHON=/path/to/vlabench/bin/python \
#     bash reproduce/eval_vlabench.sh checkpoints/vlabench/ours results/vlabench/ours [n_gpus]
# Run from the repository root. One policy server and one simulator per GPU.
set -euo pipefail
CKPT_DIR="$1"; OUT="$2"; NGPU="${3:-$(nvidia-smi -L | wc -l)}"
: "${VLABENCH_PATH:?set VLABENCH_PATH}"; : "${VLABENCH_PYTHON:?set VLABENCH_PYTHON}"
mkdir -p "$OUT"; OUT="$(realpath "$OUT")"
source reproduce/_servers.sh
GPU_LIST=$(seq -s, 0 $((NGPU-1))); PORT_LIST=$(IFS=,; echo "${PORTS[*]}")
TRACK1_TASKS=select_mahjong,insert_flower,add_condiment,select_toy,select_fruit,select_drink,select_chemistry_tube,select_book,select_painting,select_poker
export VLABENCH_RESUME_KEY="$(realpath "$CKPT_DIR")|vla|10"
for track in track_1_in_distribution track_2_cross_category track_3_common_sense track_4_semantic_instruction track_6_unseen_texture; do
    tasks=all; [[ $track == track_1_in_distribution ]] && tasks=$TRACK1_TASKS
    # A MuJoCo abort can end a task early; the per-episode log lets a second pass resume it.
    for attempt in 1 2 3; do
        VLABENCH_SAVE_DIR="$OUT/$track" GPUS="$GPU_LIST" \
            bash benchmarks/vlabench/multi_eval.sh "$track" "$tasks" 50 "$PORT_LIST" || true
        miss=$(for d in "$OUT/$track"/by_task/*/; do [[ -f "$d/$track/openwam/evaluation_result.json" ]] || basename "$d"; done | paste -sd, -)
        [[ -z "$miss" ]] && break
        echo "retrying tasks without a result: $miss"; tasks=$miss
    done
done
python3 reproduce/summarize_vlabench.py "$OUT"
