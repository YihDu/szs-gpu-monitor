# Cluster Failure Playbook (Real Lessons from This Cluster)

Every rule in `cluster-gpu-job` maps directly to a concrete failure previously hit on this Slurm-on-Kubernetes (`kjobctl` + `kubectl`) GPU cluster.

---

## 1. Reverse Proxy Breaks `kjobctl` / `kubectl` / Downloads
- **Symptom**: `kjobctl` or `kubectl` hangs / refuses connection, or HF/PyPI downloads crawl through a local reverse-proxy tunnel.
- **Fix**: Always run `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY` before every `kjobctl` / `kubectl` invocation and at the top of every worker script. Point `HF_HOME` at local shared cache (e.g., `/data/hf`).

## 2. Host RAM `--mem` Two-Sided Trap (`Pending` Stall vs `Exit 137 OOMKilled`)
- **Symptom A**: Multi-node submission with `--mem=1024G` hits node/queue Host RAM quota and stalls in `Pending`.
- **Symptom B**: 8-GPU job with `--mem=256G` or `384G` (especially 8 independent processes loading checkpoints simultaneously) gets killed with `Exit 137 OOMKilled`.
- **Fix**: Default 8-GPU jobs to **`--mem=512G`**. Stagger independent heavy-loading workers by ~15s on the same node. Only increase `--mem` if an actual `Exit 137` occurs and check queue headroom first.

## 3. Low SM Utilization During Large-Scale Offline Feature Extraction / Inference
- **Symptom**: Holding 32–64 GPUs for a small-model (e.g., 4B VLM / VAE) encoding pass at ~12 GB VRAM and ~20–30% SM draws immediate cluster scrutiny.
- **Fix**:
  - Increase inference batch size or run multiple workers per GPU until SM ≥ 70%.
  - Never over-allocate GPUs for IO-bound preprocessing; either optimize throughput so the pass finishes in < 5 minutes at high SM, or downsize GPU count to match IO bandwidth.

## 4. Single-GPU Eval / Serial Phase Holding 8 GPUs (7 Cards at 0% SM)
- **Symptom**: Running a single-GPU evaluation, video render, or checkpoint export inside an 8-GPU allocation leaves GPUs 1–7 at 0% SM.
- **Fix**: Either split into an explicit 1-GPU job (`--gpus-per-task=nvidia.com/gpu:1`) OR shard evaluation suites/samples across all 8 GPUs (`CUDA_VISIBLE_DEVICES=0..7` in parallel) with balanced runtimes so all 8 cards finish close together.

## 5. Chasing Vanity VRAM Triggers Edge CUDA OOM (`>99%` VRAM)
- **Symptom**: Relaxing gradient checkpointing too aggressively just to "fill VRAM" pushes peak memory slightly past the 140 GB limit (e.g., `140.2 GB`) and crashes on step 1 or during a loss spike.
- **Fix**: **SM utilization is the metric to maximize, NOT VRAM.** Leave ≥ 6–8 GB VRAM headroom (even 60–90 GB is totally fine if SM is 95–100%). Only relax checkpointing or raise micro-batch when SM is starved.

## 6. Double Activation Checkpointing / Framework Wrappers
- **Symptom**: Enabling both model-internal gradient checkpointing AND FSDP2 `checkpoint_wrapper` hurts throughput or throws `AttributeError` on framework attributes.
- **Fix**: Run a local 1-step / 1-GPU smoke check whenever changing checkpointing or FSDP wrappers before launching multi-node jobs.

## 7. Instant Crash or Silent No-Op from Untested Launcher / Config Typos
- **Symptom A**: Wrong `.py` filename or missing `PYTHONPATH` in a worker script causes 24–32 GPUs to crash seconds after binding, forcing kill + resubmit churn.
- **Symptom B**: Config dataset/source names don't match exact runtime names, so training runs at 99% SM while a key feature (`prob=0`) is silently disabled.
- **Fix**: Always run `preflight_sbatch.sh` + `py_compile` + verify key config values/source names in step-0 startup logs before walking away.

## 8. Zombie / Orphan Jobs & Cross-Project Interference
- **Symptom**: Completed/errored jobs linger in `kubectl get jobs`, or an overly broad `kubectl delete` risks touching another project's pods in the same namespace.
- **Fix**: Write every submitted job ID to a wave-specific ledger file (`*_jobs.txt`). Only operate on job IDs in that ledger, and clean up `Completed`/`Failed` jobs promptly.

## 9. Fractional-GPU Jobs Fragmenting 8-GPU Nodes or Blocking Sibling GPUs
- **Symptom A**: Submitting several 2-GPU or 4-GPU jobs scatters across multiple 8-GPU hosts, leaving fragmented nodes where no 8-GPU job can schedule.
- **Symptom B**: A 1-GPU or 4-GPU job requests whole-node CPU/RAM (e.g., `--cpus-per-task=64 --mem=512G`), starving host CPU/RAM so the remaining 7 or 4 GPUs on that physical machine become unschedulable.
- **Fix**:
  - Prefer whole 8-GPU nodes (`--gpus-per-task=nvidia.com/gpu:8`) for multi-GPU training/eval (pack two 4-GPU experiments into one 8-GPU pod if needed).
  - Never submit `--nodes > 1` with `< 8` GPUs per node.
  - On 1-GPU or 4-GPU jobs, scale CPU and RAM strictly down to the node fraction (`1 GPU`: `4–16` CPUs, `64–128G` RAM; `4 GPUs`: `16–32` CPUs, `<= 256G` RAM).
