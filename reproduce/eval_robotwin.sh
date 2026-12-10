#!/usr/bin/env bash
# Evaluate one checkpoint on RoboTwin 2.0 as in the main results (Tab. 7 of the paper): 50 tasks, clean and
# randomized scenes, 20 episodes per task and scene type (RoboTwin's eval seeds; unseen textures in randomized scenes).
#   ROBOTWIN_PATH=/path/to/RoboTwin ROBOTWIN_PYTHON=/path/to/robotwin/bin/python \
#     bash reproduce/eval_robotwin.sh checkpoints/robotwin/ours results/robotwin/ours [n_gpus] [clients_per_server]
# Run from the repository root. The server keeps one policy per connection, so several simulators can
# share one server (we used 3 per GPU); results do not depend on this number.
set -euo pipefail
CKPT_DIR="$1"; OUT="$2"; NGPU="${3:-$(nvidia-smi -L | wc -l)}"; CPS="${4:-3}"
: "${ROBOTWIN_PATH:?set ROBOTWIN_PATH}"; : "${ROBOTWIN_PYTHON:?set ROBOTWIN_PYTHON}"
mkdir -p "$OUT"; OUT="$(realpath "$OUT")"
TASKS=(adjust_bottle beat_block_hammer blocks_ranking_rgb blocks_ranking_size click_alarmclock click_bell
  dump_bin_bigbin grab_roller handover_block handover_mic hanging_mug lift_pot move_can_pot move_pillbottle_pad
  move_playingcard_away move_stapler_pad open_laptop open_microwave pick_diverse_bottles pick_dual_bottles
  place_a2b_left place_a2b_right place_bread_basket place_bread_skillet place_burger_fries place_can_basket
  place_cans_plasticbox place_container_plate place_dual_shoes place_empty_cup place_fan place_mouse_pad
  place_object_basket place_object_scale place_object_stand place_phone_stand place_shoe press_stapler
  put_bottles_dustbin put_object_cabinet rotate_qrcode scan_object shake_bottle_horizontally shake_bottle
  stack_blocks_three stack_blocks_two stack_bowls_three stack_bowls_two stamp_seal turn_switch)
source reproduce/_servers.sh
for cfg in demo_clean demo_randomized; do
    mkdir -p "$OUT/$cfg/logs"; QUEUE="$OUT/$cfg/queue"; : > "$QUEUE"
    for t in "${TASKS[@]}"; do grep -qa "Success rate" "$OUT/$cfg/logs/$t.log" 2>/dev/null || echo "$t" >> "$QUEUE"; done
    worker() {  # <gpu> <port>: take tasks from the queue until it is empty
        local g=$1 port=$2 t
        while true; do
            t=$(flock "$QUEUE" bash -c 'head -1 "$0"; sed -i 1d "$0"' "$QUEUE"); [[ -n "$t" ]] || break
            ROBOTWIN_TEST_NUM=20 ROBOTWIN_RUNTIME_ROOT="$OUT/runtime" \
                bash benchmarks/robotwin/single_eval.sh "$t" "$cfg" openwam "$g" "$port" 127.0.0.1 > "$OUT/$cfg/logs/$t.log" 2>&1 || true
            echo "[$cfg] $t: $(grep -a 'Success rate' "$OUT/$cfg/logs/$t.log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g')"
        done
    }
    wpids=()
    for g in $(seq 0 $((NGPU-1))); do for c in $(seq 1 "$CPS"); do worker "$g" "${PORTS[$g]}" & wpids+=($!); done; done
    wait "${wpids[@]}"
    python3 reproduce/summarize_robotwin.py "$OUT/$cfg"
done
