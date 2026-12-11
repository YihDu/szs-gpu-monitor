---
name: cluster-gpu-job
description: >-
  Use this skill whenever submitting, launching, scaling, monitoring, or auditing
  GPU jobs on this Slurm-on-Kubernetes cluster (`kjobctl create slurm` / `kubectl`).
  Enforces pre-flight validation, right-sized GPU allocation, strict post-launch SM
  utilization gating (allowing flexible VRAM without OOM), fail-fast teardown of
  idle/broken jobs, and safe job-ledger hygiene.
---

# Cluster GPU Job Submission & High-Utilization Gate

This cluster strictly polices GPU compute utilization (**SM utilization**). Low SM utilization or idle GPUs quickly trigger cluster alerts, whereas **VRAM does not need to be artificially maxed out**—only avoid OOM and avoid tiny batches that starve SM.

Follow this 5-stage gate for **every** GPU job submission (training, evaluation, inference, or data pre-encoding).

---

## Stage 0 — Right-Size, Whole-Node Packing & Prevent Idle Cards (Before Writing Scripts)

1. **Prefer whole 8-GPU nodes; never starve sibling GPUs on fractional allocations**:
   - **Multi-GPU workloads → prefer whole 8-GPU nodes (`--gpus-per-task=nvidia.com/gpu:8`)** to avoid fragmenting 8-GPU machines. Avoid requesting 2/4/6 GPUs unless necessary; if you have two independent 4-GPU runs, prefer packing them into one 8-GPU pod (`CUDA_VISIBLE_DEVICES=0..3` & `4..7`) rather than fragmenting two nodes.
   - **Multi-node jobs (`--nodes > 1`)** must always request **8 GPUs per node** (never `--nodes=2` with 4 GPUs/node).
   - **When requesting 1 GPU or 4 GPUs, strictly scale `--cpus-per-task` and `--mem` down proportionally** so you NEVER exhaust the node's CPU/RAM quota and block the remaining GPUs on that same 8-GPU machine:

   | GPU Request | Recommended Use | `--cpus-per-task` | `--mem` | Hard Rule |
   |---|---|---|---|---|
   | **8 GPUs (default)** | Training, large parallel eval / encoding | `32`–`64` | `512G` | Do not request `1024G` across waves (stalls `Pending`) or `<384G` (`Exit 137`); all 8 cards must be busy |
   | **4 GPUs (avoid if packable)** | Only when 1 job cannot scale to 8 GPUs or pair on 1 node | `16`–`32` (≤ half node) | `256G` (≤ half node) | Never request `>= 512G` RAM or `> 32` CPUs (blocks the other 4 GPUs on the host) |
   | **1 GPU** | Single-GPU eval, demo server, debug, light inference | `4`–`16` (≤ 1/8 node) | `64G`–`128G` (≤ 1/8 node) | Never request `> 128G` RAM or `> 16` CPUs (blocks the other 7 GPUs on the host) |

   - **Never** hold 8 GPUs for a 1-GPU task (7 cards at 0% SM is unacceptable). For multi-GPU eval / offline encoding, shard data evenly across **all** requested GPUs (1 worker per GPU) or pack multiple workers per GPU if single-stream SM < 70%.
   - **Small-model offline inference** (e.g., 4B VLM / VAE feature extraction): batch aggressively and keep total wall time short. Do **not** hold 32–64 GPUs at 20–30% SM.
2. **Prioritize SM throughput over vanity VRAM**:
   - Ensure async data loading (`num_workers > 0` / background prefetch), `torch.compile` / fused kernels where verified, and no synchronous CPU bottlenecks inside the step loop.
   - Do **not** push activation checkpointing / batch size to the absolute VRAM edge (e.g., exceeding 96% of 140 GB H200/H20Z causes instant CUDA OOM). Keep **≥ 6–8 GB VRAM headroom** while targeting **SM ≥ 85–95%**.
3. **Mandatory script hygiene**:
   - Start worker scripts with `set -euo pipefail`.
   - Always clear reverse-proxy env vars (`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY`), set local cache paths (e.g., `HF_HOME="${HF_HOME:-/data/hf}"`), `PYTHONUNBUFFERED=1`, `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`, and `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`.

---

## Stage 1 — Pre-Flight Static & Smoke Check (Zero-Waste Gate)

Before calling `kjobctl`, catch syntax, path, CLI-flag, and config typos locally so you never burn cluster scheduling on instant crashes or silent no-ops:

1. Run the pre-flight checker bundled in this skill directory (`./scripts/preflight_sbatch.sh`):
   ```bash
   ./scripts/preflight_sbatch.sh <launch_script.sh> [worker_script.sh] [config.yaml]
   ```
2. Verify code & config integrity:
   - Run `python3 -m py_compile` on any modified `.py` entrypoints and existing unit tests.
   - Double-check **exact** `PYTHONPATH`, entrypoint filenames, CLI flags, and config keys (especially dataset/source names so sampling weights or negative-example flags do not silently resolve to `0`).
   - When modifying model forward, FSDP/checkpointing wrappers, or loss paths, run a quick **1-GPU or 1-step smoke check** before fanning out to 16–64 GPUs.
3. Maintain a **job ledger file** (e.g., `<log_dir>/<wave>_jobs.txt`) recording every job ID you create. **Never touch or delete jobs that are not yours.**

---

## Stage 2 — Submit via `kjobctl` (Proxy-Free)

Always unset proxy variables before any `kjobctl` or `kubectl` command:

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
kjobctl create slurm -p slurm-profile -- /abs/path/to/launch.sh [args...]
```

Within **30–60 seconds**, confirm scheduling (auto-detecting namespace from `${KUBE_USER_NAMESPACE}` or current `kubectl` context):
```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
NS="${KUBE_USER_NAMESPACE:-$(kubectl config view --minify -o jsonpath='{.contexts[0].context.namespace}')}"
kubectl get pods -n "${NS}" -l job-name=<job-name> -o wide
```
- If stuck `Pending` for > 2 minutes, run `kubectl describe pod -n "${NS}" <pod>` immediately (most commonly `--mem` quota or GPU quota) instead of waiting blindly.
- Avoid tight polling loops (`watch -n 1` / rapid repeated `kubectl`); use deliberate check intervals (60–180s).

---

## Stage 3 — Mandatory Post-Launch Live `nvidia-smi` Gate

**`Pod Running` is NOT proof of health.** After the pod reaches `Running` and finishes model load / `torch.compile` warmup (typically **2–4 minutes**), run the multi-sample GPU audit script (`./scripts/audit_gpu_util.sh`) on **every** launched job:

```bash
./scripts/audit_gpu_util.sh <job-name> --mode train --samples 3 --interval 10
```
*(Use `--mode infer` for offline encoding / batched evaluation jobs. Pass `--namespace <ns>` only if overriding auto-detected namespace.)*

### Pass / Fail Thresholds

| Metric | `train` mode | `infer` / `eval` mode | Notes |
|---|---|---|---|
| **Pod status** | `Running`, 0 restarts | `Running`, 0 restarts | Zero tracebacks / OOM in recent logs |
| **Mean SM util (3 samples)** | **≥ 85%** | **≥ 70%** | Hard gate — primary cluster SLA |
| **Min per-GPU SM util** | **≥ 70%** | **≥ 50%** | Catches 1-GPU-on-8-GPU & rank stragglers |
| **Idle GPUs (avg SM < 15%)** | **0** | **0** | Any idle card = immediate FAIL |
| **VRAM** | **No lower bound**; warn if **≥ 96%** | **No lower bound**; warn if **≥ 96%** | Only avoid OOM; do not chase 100% VRAM |
| **Progress** | Step / loss advancing | Items/s advancing | Confirm no silent deadlock |

---

## Stage 4 — Fail-Fast Remediation & Clean Teardown

1. **If any job FAILS the Stage 3 gate** (crashed, OOM, idle card, or sustained SM < 60% after warmup):
   - Immediately check logs: `kubectl logs -n "${NS}" <pod> --tail=60`.
   - Consult [references/failure_playbook.md](./references/failure_playbook.md) for root causes and verified fixes (DataLoader starvation, redundant checkpointing, edge OOM, single-GPU eval holding 8 GPUs, `--mem` stall, etc.).
   - **Never leave an idle or broken job occupying GPUs.** Delete it immediately (`kubectl delete job -n "${NS}" <job-name>`), fix the root cause, re-run Stage 1, and relaunch.
2. **Lifecycle & deadline hygiene**:
   - Every long-running job must have a finite step cap or an explicit hard-stop schedule.
   - Delete `Completed` and `Failed` jobs promptly once checkpoints/logs are verified, and confirm `0` lingering pods for your wave at teardown.

---

## Reference Materials

- [references/failure_playbook.md](./references/failure_playbook.md) — Historical failure catalog from this cluster (root causes and verified fixes).
- [scripts/preflight_sbatch.sh](./scripts/preflight_sbatch.sh) — Pre-submission static checker for `#SBATCH` headers, proxy hygiene, script syntax, and config existence.
- [scripts/audit_gpu_util.sh](./scripts/audit_gpu_util.sh) — Multi-sample live `kubectl exec nvidia-smi` gate enforcing SM utilization while allowing flexible VRAM.
