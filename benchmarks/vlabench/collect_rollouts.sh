#!/usr/bin/env bash
# Collect recorded policy rollouts for one VLABench task (see collect_rollouts.py).
# Args: <task> <n_episodes> <seed_base> <port> <save_dir> <collector> [host]
# Env:  VLABENCH_PATH (required), VLABENCH_PYTHON, POLICY_CONFIG_PATH, MUJOCO_EGL_DEVICE_ID,
#       VLABENCH_MAX_RESTARTS (default 10)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
task="${1:?task}"; n_episodes="${2:?n_episodes}"; seed_base="${3:?seed_base}"
port="${4:?port}"; save_dir="${5:?save_dir}"; collector="${6:?collector}"; host="${7:-127.0.0.1}"

: "${VLABENCH_PATH:?VLABENCH_PATH must point to the VLABench repo}"
python_bin="${VLABENCH_PYTHON:-python}"
policy_config="${POLICY_CONFIG_PATH:-${SCRIPT_DIR}/policy_config.yml}"
[[ -f "${policy_config}" ]] || { echo "[ERROR] policy config not found: ${policy_config}" >&2; exit 1; }

export PYTHONPATH="${VLABENCH_PATH}:${SCRIPT_DIR}:${PYTHONPATH:-}"
export VLABENCH_ROOT="${VLABENCH_ROOT:-${VLABENCH_PATH}/VLABench}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"

# collect_rollouts.py logs every episode and resumes from that log (a MuJoCo
# SIGABRT costs one episode); status 3 = a restart cannot help.
max_runs="${VLABENCH_MAX_RESTARTS:-10}"
for (( run = 1; run <= max_runs; run++ )); do
    status=0
    PYTHONUNBUFFERED=1 "${python_bin}" "${SCRIPT_DIR}/collect_rollouts.py" \
        --config "${policy_config}" --task "${task}" --n-episodes "${n_episodes}" --seed-base "${seed_base}" \
        --save-dir "${save_dir}" --collector "${collector}" --host "${host}" --port "${port}" || status=$?
    (( status == 0 )) && exit 0
    (( status == 3 )) && { echo "[collect] fatal (status 3), not restarting" >&2; exit 3; }
    echo "[collect] exited with status ${status} (run ${run}/${max_runs}); resuming from the per-episode log" >&2
done
echo "[collect] giving up on ${task} after ${max_runs} runs" >&2
exit 1
