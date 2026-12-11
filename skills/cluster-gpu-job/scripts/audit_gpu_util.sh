#!/usr/bin/env bash
# Live multi-sample GPU utilization gate for Slurm-on-K8s jobs.
# Enforces high SM utilization (cluster SLA) while allowing flexible VRAM (only guards OOM).
#
# Usage:
#   audit_gpu_util.sh <job-name> [--namespace <ns>] [--mode train|infer]
#                     [--samples 3] [--interval 10] [--min-mean-sm N] [--min-gpu-sm N]
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <job-name> [--namespace <ns>] [--mode train|infer] [--samples 3] [--interval 10]" >&2
  exit 2
fi

JOB_NAME="$1"
shift

NAMESPACE="${KUBE_USER_NAMESPACE:-}"
MODE="train"
SAMPLES=3
INTERVAL=10
MIN_MEAN_SM=""
MIN_GPU_SM=""
MAX_VRAM_PCT=96

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--namespace) NAMESPACE="$2"; shift 2 ;;
    --mode)         MODE="$2"; shift 2 ;;
    --samples)      SAMPLES="$2"; shift 2 ;;
    --interval)     INTERVAL="$2"; shift 2 ;;
    --min-mean-sm)  MIN_MEAN_SM="$2"; shift 2 ;;
    --min-gpu-sm)   MIN_GPU_SM="$2"; shift 2 ;;
    --max-vram-pct) MAX_VRAM_PCT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${NAMESPACE}" ]]; then
  NAMESPACE="$(kubectl config view --minify -o jsonpath='{.contexts[0].context.namespace}' 2>/dev/null || true)"
fi
if [[ -z "${NAMESPACE}" ]]; then
  echo "[FAIL] Could not auto-detect namespace; set KUBE_USER_NAMESPACE or pass --namespace <ns>." >&2
  exit 2
fi

if [[ -z "${MIN_MEAN_SM}" ]]; then
  if [[ "${MODE}" == "infer" ]]; then MIN_MEAN_SM=70; else MIN_MEAN_SM=85; fi
fi
if [[ -z "${MIN_GPU_SM}" ]]; then
  if [[ "${MODE}" == "infer" ]]; then MIN_GPU_SM=50; else MIN_GPU_SM=70; fi
fi

PODS=$(kubectl get pods -n "${NAMESPACE}" -l "job-name=${JOB_NAME}" -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.status.phase}{" "}{.status.containerStatuses[0].restartCount}{" "}{.status.containerStatuses[0].state.waiting.reason}{"\n"}{end}' 2>/dev/null || true)

if [[ -z "${PODS}" ]]; then
  echo "[FAIL] No pods found for job-name=${JOB_NAME} in namespace=${NAMESPACE}"
  exit 1
fi

echo "=== GPU Utilization Gate: job=${JOB_NAME} ns=${NAMESPACE} mode=${MODE} (target mean_sm>=${MIN_MEAN_SM}%, min_gpu_sm>=${MIN_GPU_SM}%, vram_warn>=${MAX_VRAM_PCT}%) ==="

OVERALL_RC=0

while read -r POD PHASE RESTARTS WAIT_REASON; do
  [[ -z "${POD}" ]] && continue
  RESTARTS="${RESTARTS:-0}"
  WAIT_REASON="${WAIT_REASON:-none}"
  echo ""
  echo "--- Pod: ${POD} | phase=${PHASE} | restarts=${RESTARTS} | wait=${WAIT_REASON} ---"

  if [[ "${PHASE}" != "Running" || "${WAIT_REASON}" != "none" ]]; then
    echo "[FAIL] Pod is not cleanly Running (phase=${PHASE}, wait=${WAIT_REASON}). Recent events/logs:"
    kubectl describe pod -n "${NAMESPACE}" "${POD}" | tail -n 15 || true
    kubectl logs -n "${NAMESPACE}" "${POD}" --tail=20 2>/dev/null || true
    OVERALL_RC=1
    continue
  fi

  if [[ "${RESTARTS}" -gt 0 ]]; then
    echo "[WARN] Pod has restarts=${RESTARTS}; inspect logs for OOM or crash loops."
  fi

  TMP_CSV=$(mktemp)
  trap 'rm -f "${TMP_CSV}"' EXIT

  SAMPLE_OK=1
  for ((s=1; s<=SAMPLES; s++)); do
    if ! OUT=$(kubectl exec -n "${NAMESPACE}" "${POD}" -- \
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw \
      --format=csv,noheader,nounits 2>/dev/null); then
      echo "[FAIL] nvidia-smi exec failed on pod ${POD} (sample ${s}/${SAMPLES})"
      SAMPLE_OK=0
      break
    fi
    echo "${OUT}" | awk -v sample="${s}" '{print sample "," $0}' >> "${TMP_CSV}"
    if [[ "${s}" -lt "${SAMPLES}" ]]; then
      sleep "${INTERVAL}"
    fi
  done

  if [[ "${SAMPLE_OK}" -ne 1 || ! -s "${TMP_CSV}" ]]; then
    OVERALL_RC=1
    rm -f "${TMP_CSV}"
    continue
  fi

  if ! python3 - "${TMP_CSV}" "${MIN_MEAN_SM}" "${MIN_GPU_SM}" "${MAX_VRAM_PCT}" <<'PY'
import csv, sys
from collections import defaultdict

csv_path = sys.argv[1]
min_mean_sm = float(sys.argv[2])
min_gpu_sm = float(sys.argv[3])
max_vram_pct = float(sys.argv[4])

by_gpu = defaultdict(list)
with open(csv_path) as f:
    for row in csv.reader(f):
        if len(row) < 6:
            continue
        gpu_idx = int(row[1].strip())
        sm = float(row[2].strip())
        mem_used = float(row[3].strip())
        mem_tot = float(row[4].strip())
        try:
            pwr = float(row[5].strip())
        except ValueError:
            pwr = 0.0
        by_gpu[gpu_idx].append((sm, mem_used, mem_tot, pwr))

if not by_gpu:
    print("[FAIL] No GPU rows parsed from nvidia-smi.")
    sys.exit(1)

gpu_means = []
idle_gpus = []
vram_warns = []

print(f"{'GPU':>3} | {'Avg SM%':>7} | {'Min/Max SM%':>11} | {'VRAM (GiB)':>16} | {'VRAM%':>6} | {'Power(W)':>8}")
print("-" * 68)
for idx in sorted(by_gpu):
    rows = by_gpu[idx]
    sms = [r[0] for r in rows]
    mems = [r[1] for r in rows]
    tot = rows[-1][2]
    pwrs = [r[3] for r in rows]
    avg_sm = sum(sms) / len(sms)
    avg_mem_gib = (sum(mems) / len(mems)) / 1024.0
    tot_gib = tot / 1024.0
    vram_pct = (max(mems) / tot * 100.0) if tot > 0 else 0.0
    avg_pwr = sum(pwrs) / len(pwrs)
    gpu_means.append((idx, avg_sm))
    if avg_sm < 15.0:
        idle_gpus.append((idx, avg_sm))
    if vram_pct >= max_vram_pct:
        vram_warns.append((idx, vram_pct, max(mems) / 1024.0, tot_gib))
    print(f"{idx:>3} | {avg_sm:>6.1f}% | {min(sms):>4.0f}%/{max(sms):<5.0f}% | {avg_mem_gib:>6.1f}/{tot_gib:<6.1f}GiB | {vram_pct:>5.1f}% | {avg_pwr:>7.1f}W")

overall_mean_sm = sum(v for _, v in gpu_means) / len(gpu_means)
worst_idx, worst_sm = min(gpu_means, key=lambda x: x[1])

print("-" * 68)
print(f"Summary: GPUs={len(gpu_means)} | Mean SM={overall_mean_sm:.1f}% | Lowest GPU=GPU{worst_idx} ({worst_sm:.1f}%)")

failed = False
if idle_gpus:
    print(f"[FAIL] Idle GPU(s) detected (<15% SM): {[(i, round(v,1)) for i,v in idle_gpus]}")
    failed = True
if overall_mean_sm < min_mean_sm:
    print(f"[FAIL] Mean SM {overall_mean_sm:.1f}% < threshold {min_mean_sm:.1f}%")
    failed = True
if worst_sm < min_gpu_sm:
    print(f"[FAIL] Straggler GPU{worst_idx} SM {worst_sm:.1f}% < per-GPU floor {min_gpu_sm:.1f}%")
    failed = True
for idx, pct, used_g, tot_g in vram_warns:
    print(f"[WARN] OOM-risk VRAM headroom tight on GPU{idx}: {used_g:.1f}/{tot_g:.1f} GiB ({pct:.1f}% >= {max_vram_pct}%)")

if failed:
    print("VERDICT: FAIL — diagnose bottleneck or delete job immediately; do NOT leave low-util GPUs running.")
    sys.exit(1)
print("VERDICT: PASS — SM utilization meets cluster SLA (VRAM flexible, no OOM risk).")
PY
  then
    OVERALL_RC=1
  fi

  # Also show last 4 log lines to confirm step progression and no traceback
  echo "Recent logs:"
  kubectl logs -n "${NAMESPACE}" "${POD}" --tail=4 2>/dev/null || true
  rm -f "${TMP_CSV}"
done <<< "${PODS}"

exit "${OVERALL_RC}"
