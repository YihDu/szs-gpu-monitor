#!/usr/bin/env bash
# Pre-flight static validator for Slurm-on-K8s (kjobctl) launch & worker scripts.
# Usage: preflight_sbatch.sh <launch_script.sh> [worker_script.sh] [config.yaml]
set -euo pipefail

LAUNCH="${1:?Usage: preflight_sbatch.sh <launch_script.sh> [worker_script.sh] [config.yaml]}"
WORKER="${2:-}"
CONFIG="${3:-}"

ERRORS=0
WARNS=0

err()  { echo "[FAIL] $*"; ERRORS=$((ERRORS + 1)); }
warn() { echo "[WARN] $*"; WARNS=$((WARNS + 1)); }
ok()   { echo "[ OK ] $*"; }

if [[ ! -f "${LAUNCH}" ]]; then
  err "Launch script not found: ${LAUNCH}"
  exit 1
fi

# 1. Syntax check launch script
if bash -n "${LAUNCH}"; then
  ok "bash -n passed: ${LAUNCH}"
else
  err "Syntax error in launch script: ${LAUNCH}"
fi

# 2. Check #SBATCH directives (GPUs, Nodes, CPUs, Host RAM proportionality)
NODES_LINE=$(grep -E '^#SBATCH[[:space:]]+--nodes=' "${LAUNCH}" || true)
GPUS_LINE=$(grep -E '^#SBATCH[[:space:]]+--gpus-per-task=' "${LAUNCH}" || true)
CPUS_LINE=$(grep -E '^#SBATCH[[:space:]]+--cpus-per-task=' "${LAUNCH}" || true)
MEM_LINE=$(grep -E '^#SBATCH[[:space:]]+--mem=' "${LAUNCH}" || true)
OUT_LINE=$(grep -E '^#SBATCH[[:space:]]+--output=' "${LAUNCH}" || true)
ERR_LINE=$(grep -E '^#SBATCH[[:space:]]+--error=' "${LAUNCH}" || true)

NODES_COUNT=$(echo "${NODES_LINE}" | sed -n 's/.*--nodes=\([0-9]\+\).*/\1/p' | head -n 1 || true)
GPU_COUNT=$(echo "${GPUS_LINE}" | sed -n 's/.*nvidia\.com\/gpu:\([0-9]\+\).*/\1/p' | head -n 1 || true)
CPU_COUNT=$(echo "${CPUS_LINE}" | sed -n 's/.*--cpus-per-task=\([0-9]\+\).*/\1/p' | head -n 1 || true)
MEM_GB=$(echo "${MEM_LINE}" | sed -n 's/.*--mem=\([0-9]\+\)[Gg].*/\1/p' | head -n 1 || true)

if [[ -z "${GPUS_LINE}" ]]; then
  warn "Missing #SBATCH --gpus-per-task=nvidia.com/gpu:<N> in ${LAUNCH}"
else
  ok "GPU request: ${GPUS_LINE}"
  if ! echo "${GPUS_LINE}" | grep -q 'nvidia\.com/gpu:'; then
    warn "Expected nvidia.com/gpu:<N> syntax in: ${GPUS_LINE}"
  fi
fi

# Multi-node fractional GPU check & fragmentation warning
if [[ -n "${NODES_COUNT}" && "${NODES_COUNT}" -gt 1 && -n "${GPU_COUNT}" && "${GPU_COUNT}" -lt 8 ]]; then
  err "Multi-node job (--nodes=${NODES_COUNT}) requests only ${GPU_COUNT} GPUs/node; multi-node jobs must use full 8-GPU nodes."
fi
if [[ -n "${GPU_COUNT}" && "${GPU_COUNT}" -gt 1 && "${GPU_COUNT}" -lt 8 ]]; then
  warn "Fractional multi-GPU request (${GPU_COUNT} GPUs) fragments an 8-GPU node; prefer packing into a full 8-GPU node when possible, and keep CPU/RAM <= ${GPU_COUNT}/8 of host."
fi

# Proportional CPU check (prevent 1-GPU / 4-GPU jobs from starving sibling GPUs on an 8-GPU host)
if [[ -z "${CPUS_LINE}" ]]; then
  warn "Missing #SBATCH --cpus-per-task=... (recommended: 8GPU->32-64, 4GPU->16-32, 1GPU->4-16)"
else
  ok "CPU request: ${CPUS_LINE}"
  if [[ -n "${GPU_COUNT}" && -n "${CPU_COUNT}" ]]; then
    if [[ "${GPU_COUNT}" -eq 1 ]]; then
      if [[ "${CPU_COUNT}" -gt 32 ]]; then
        err "cpus=${CPU_COUNT} on a 1-GPU job over-allocates host CPUs and can block sibling GPUs on an 8-GPU node; keep <= 16."
      elif [[ "${CPU_COUNT}" -gt 16 ]]; then
        warn "cpus=${CPU_COUNT} on a 1-GPU job is high for 1/8 of an 8-GPU node; prefer 4-16."
      fi
    elif [[ "${GPU_COUNT}" -lt 8 ]]; then
      MAX_WARN_CPU=$((GPU_COUNT * 8))
      MAX_FAIL_CPU=$((GPU_COUNT * 16))
      if [[ "${CPU_COUNT}" -gt "${MAX_FAIL_CPU}" ]]; then
        err "cpus=${CPU_COUNT} on a ${GPU_COUNT}-GPU job exceeds proportional host share (>${MAX_FAIL_CPU}) and risks blocking sibling GPUs."
      elif [[ "${CPU_COUNT}" -gt "${MAX_WARN_CPU}" ]]; then
        warn "cpus=${CPU_COUNT} on a ${GPU_COUNT}-GPU job exceeds ${GPU_COUNT}x8=${MAX_WARN_CPU} CPUs; check sibling-GPU headroom."
      fi
    fi
  fi
fi

# Proportional Host RAM check
if [[ -z "${MEM_LINE}" ]]; then
  warn "Missing #SBATCH --mem=... (recommended: 8GPU->512G, 4GPU->256G, 1GPU->64G-128G)"
else
  ok "Host RAM request: ${MEM_LINE}"
  if [[ -n "${GPU_COUNT}" && -n "${MEM_GB}" ]]; then
    if [[ "${GPU_COUNT}" -ge 8 ]]; then
      if [[ "${MEM_GB}" -ge 1024 ]]; then
        warn "mem=${MEM_GB}G on 8-GPU pod can hit queue/node memory quota and stall Pending; prefer 512G unless proven OOMKilled (Exit 137)."
      elif [[ "${MEM_GB}" -lt 384 ]]; then
        warn "mem=${MEM_GB}G on 8-GPU pod risks Host RAM Exit 137 OOMKilled; prefer 512G."
      fi
    elif [[ "${GPU_COUNT}" -eq 1 ]]; then
      if [[ "${MEM_GB}" -gt 256 ]]; then
        err "mem=${MEM_GB}G on a 1-GPU job hogs host RAM and can block the other 7 GPUs on the same node; keep <= 128G."
      elif [[ "${MEM_GB}" -gt 128 ]]; then
        warn "mem=${MEM_GB}G on a 1-GPU job is high for 1/8 of an 8-GPU node; prefer 64G-128G."
      fi
    else
      MAX_WARN_MEM=$((GPU_COUNT * 64))
      MAX_FAIL_MEM=$((GPU_COUNT * 128))
      if [[ "${MEM_GB}" -ge "${MAX_FAIL_MEM}" ]]; then
        err "mem=${MEM_GB}G on a ${GPU_COUNT}-GPU job hogs host RAM (>=${MAX_FAIL_MEM}G) and risks blocking the remaining $((8 - GPU_COUNT)) GPUs on the node; keep <= ${MAX_WARN_MEM}G."
      elif [[ "${MEM_GB}" -gt "${MAX_WARN_MEM}" ]]; then
        warn "mem=${MEM_GB}G on a ${GPU_COUNT}-GPU job exceeds proportional ${MAX_WARN_MEM}G (64G/GPU); ensure sibling GPUs remain schedulable."
      fi
    fi
  fi
fi

# 3. Ensure log parent directories exist
for line in "${OUT_LINE}" "${ERR_LINE}"; do
  [[ -z "${line}" ]] && continue
  log_path="${line#*=}"
  log_dir="$(dirname "${log_path}")"
  if [[ ! -d "${log_dir}" ]]; then
    warn "Log directory does not exist yet: ${log_dir} (create with mkdir -p before submitting)"
  else
    ok "Log dir exists: ${log_dir}"
  fi
done

# 4. Auto-detect worker script if not provided explicitly
if [[ -z "${WORKER}" ]]; then
  DETECTED=$(grep -Eo '/[^[:space:]"'"'"']+\.sh' "${LAUNCH}" | grep -v '^/bin/bash$' | grep -v '^/usr/bin/env$' | head -n 1 || true)
  if [[ -n "${DETECTED}" ]]; then
    WORKER="${DETECTED}"
  fi
fi

CHECK_FILES=("${LAUNCH}")
if [[ -n "${WORKER}" ]]; then
  if [[ ! -f "${WORKER}" ]]; then
    err "Referenced worker script does not exist: ${WORKER}"
  else
    CHECK_FILES+=("${WORKER}")
    if bash -n "${WORKER}"; then
      ok "bash -n passed: ${WORKER}"
    else
      err "Syntax error in worker script: ${WORKER}"
    fi
  fi
fi

# 5. Check worker hygiene: set -euo pipefail, proxy unset, multi-GPU dispatch, python target existence
COMBINED=$(cat "${CHECK_FILES[@]}")

if echo "${COMBINED}" | grep -q 'set -euo pipefail'; then
  ok "Strict shell mode (set -euo pipefail) present"
else
  warn "Missing 'set -euo pipefail' in launch/worker script"
fi

if echo "${COMBINED}" | grep -q 'unset .*http_proxy'; then
  ok "Proxy unset hygiene present"
else
  warn "Missing 'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY' in worker script"
fi

if [[ -n "${GPU_COUNT}" && "${GPU_COUNT}" -ge 8 ]]; then
  if echo "${COMBINED}" | grep -qE 'torchrun|nproc_per_node|CUDA_VISIBLE_DEVICES|shard|WORLD_SIZE|LOCAL_RANK'; then
    ok "Multi-GPU dispatch pattern detected for ${GPU_COUNT}-GPU job"
  else
    warn "8-GPU job requested, but no torchrun / CUDA_VISIBLE_DEVICES / multi-GPU sharding detected! Verify all ${GPU_COUNT} GPUs will be saturated."
  fi
fi

# Check referenced python files under repo or absolute paths
REPO_ROOT=$(echo "${COMBINED}" | sed -n 's/^REPO="\([^"]*\)"/\1/p; s/^REPO_ROOT="\([^"]*\)"/\1/p' | head -n 1 || true)
PY_REFS=$(echo "${COMBINED}" | grep -Eo '([A-Za-z0-9_./${}-]+/scripts/[A-Za-z0-9_.-]+\.py|scripts/[A-Za-z0-9_.-]+\.py)' | sort -u || true)
if [[ -n "${PY_REFS}" ]]; then
  while IFS= read -r pyref; do
    [[ -z "${pyref}" ]] && continue
    resolved="${pyref}"
    if [[ -n "${REPO_ROOT}" ]]; then
      resolved="${resolved//\$\{REPO\}/${REPO_ROOT}}"
      resolved="${resolved//\$REPO/${REPO_ROOT}}"
      resolved="${resolved//\$\{REPO_ROOT\}/${REPO_ROOT}}"
      resolved="${resolved//\$REPO_ROOT/${REPO_ROOT}}"
      if [[ "${resolved}" != /* ]]; then
        resolved="${REPO_ROOT}/${resolved}"
      fi
    fi
    if [[ "${resolved}" == *"$"* ]]; then
      continue
    fi
    if [[ -f "${resolved}" ]]; then
      if python3 -m py_compile "${resolved}" 2>/dev/null; then
        ok "Python target exists & compiles: ${resolved}"
      else
        err "Python syntax error (py_compile failed): ${resolved}"
      fi
    else
      err "Referenced Python entrypoint NOT FOUND: ${resolved} (from '${pyref}')"
    fi
  done <<< "${PY_REFS}"
fi

# 6. Check optional config YAML
if [[ -n "${CONFIG}" ]]; then
  if [[ ! -f "${CONFIG}" ]]; then
    err "Config file not found: ${CONFIG}"
  else
    ok "Config exists: ${CONFIG}"
  fi
fi

echo "----------------------------------------"
echo "Pre-flight summary: errors=${ERRORS}, warnings=${WARNS}"
if [[ "${ERRORS}" -gt 0 ]]; then
  echo "VERDICT: FAIL — fix all [FAIL] items before calling kjobctl."
  exit 1
fi
echo "VERDICT: PASS (review any [WARN] items above before submitting)"
