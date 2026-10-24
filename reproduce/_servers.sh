# Sourced by eval_vlabench.sh / eval_robotwin.sh: start one OpenWAM policy server per GPU (fast policy:
# --denoise-mode vla, 10 action denoising steps) and wait until all of them listen. Needs CKPT_DIR, OUT, NGPU.
PORT_BASE="${PORT_BASE:-8880}"
PORTS=(); PIDS=()
mkdir -p "$OUT/server_logs"
for g in $(seq 0 $((NGPU-1))); do
    port=$((PORT_BASE + g)); PORTS+=("$port")
    CUDA_VISIBLE_DEVICES=$g bash scripts/deploy.sh "$CKPT_DIR" --device cuda:0 --port "$port" \
        --denoise-mode vla --denoise-steps 10 > "$OUT/server_logs/server_$g.log" 2>&1 &
    PIDS+=($!)
done
stop_servers() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap stop_servers EXIT
echo "loading the model on $NGPU GPU(s) (25 GB each; a few minutes)..."
for g in $(seq 0 $((NGPU-1))); do
    until grep -q "WebSocket server started" "$OUT/server_logs/server_$g.log" 2>/dev/null; do
        kill -0 "${PIDS[$g]}" 2>/dev/null || { echo "server $g died:"; tail -20 "$OUT/server_logs/server_$g.log"; exit 1; }
        sleep 10
    done
    echo "server $g ready on port ${PORTS[$g]}"
done
