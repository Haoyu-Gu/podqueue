# podqueue

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**Zero-Dependency Shared-Filesystem Distributed GPU Scheduler & Cooperative Standby Engine**

A pure Python 3.8+ standard-library distributed GPU scheduler built for constrained multi-node container clusters where compute Pods have **no SSH control plane, no listening network ports, no external databases or message brokers, and immutable preinstalled PyTorch images**—sharing only a POSIX-compliant network filesystem (CephFS / NFS / Lustre / GPFS).

## Key Features

- **Zero External Dependencies**: Pure Python 3.8+ standard library on both submission hosts and compute Pods.
- **Dual Accelerator Backends (`auto | nvidia | xpu`)**: Auto-detects `nvidia-smi` (NVIDIA GPUs) or `xpu-smi` (Kunlunxin XPUs) with dynamic per-node GPU counts (`1..16` cards).
- **POSIX Atomic Queue (Maildir Pattern)**: Atomic `os.rename()` ticket claiming, exclusive `os.link()` submission, private `control/` staging for failure/failover transitions, and per-file `EIO` fault isolation.
- **Kernel-Scoped Locking & Detached Supervision**: Linux abstract UNIX domain socket locks (zero stale lock files on `SIGKILL`), ascending-order deadlock-free reservation, `pass_fds` lock inheritance to detached `_supervise` processes (surviving daemon restarts), and `PR_SET_CHILD_SUBREAPER` process-group draining.
- **Triple-Factor Identity Verification**: Combines `/proc/sys/kernel/random/boot_id`, `/proc/<pid>/stat` start ticks, and primary IPv4 to handle containerized Pods sharing identical hostnames.
- **Cooperative Standby (`steady | wave`) & Low-Util Auto-Boost**: Prevents platform idle-reclamation with configurable VRAM/compute load (`<2s` teardown on incoming jobs) and `/proc` PPID descendant-tree filtering. For inefficient jobs whose GPU utilization stays below `--util-floor` (default `50%`) for `--boost-quiet` (`120s`), automatically co-locates a zero-extra-VRAM duty-cycled BF16 compute filler (`65%` duty cycle) with instant OOM-guard yield (`>=88%` VRAM or `<8 GiB` free), automatic high-util yield (`>=92%` for `15s`), and per-job `--no-util-boost` opt-out.
- **Heterogeneous Pool & Package-Version Routing**: Startup read-only `importlib.metadata` probing, `--pool`, `--image-group`, `--require-tag`, versioned `--require-pkg` (e.g., `diffusers>=0.27`, `!diffusers`, `transformers<5.0`), and zero-restart `cluster_config.json` hot-reload via `set-node`.
- **Scheduling, Soft Affinity, In-Place Reprioritization, DAGs, Deduplication & Retries**: Priority + resume + SJF aging, race-free in-place `set-priority` (`reprioritize`) for single jobs or entire `--workflow-id` batches, 1–4 GPU packing deferral, full-node anti-starvation reservation, `--prefer-node` soft affinity, `--after-ok / --after-any / --after-fail` DAGs with iterative 3-color DFS cycle detection, `--dedup-key`, and optional `--retries N` exponential backoff.
- **Split-Brain-Safe Offline Handoff**: Automatic 180s offline failover with receipt-first recovery (never re-runs jobs that completed right before node death) and attempt-scoped `.abort` files to stop reviving zombie supervisors.
- **Fast Observability & TUI Dashboard**: `O(limit)` fast `ls` (reverse timestamp filename scan), `why_waiting` diagnostics, `ls --json`, `show <job_id> --json`, `prune-nodes`, and a pure-stdlib `top` live terminal dashboard with estimated-time progress bars (including overtime `>100%` alerts) and `+B` boost indicators.
- **Optional Privilege-Drop Sandbox**: `src/gpu_sandbox.py` provides optional UID/GID drop, `PR_SET_NO_NEW_PRIVS`, and Linux mount-namespace read-only shared-filesystem isolation.

## Repository Layout

```text
podqueue/
├── src/
│   ├── gpu_standby.py                 # Dual-backend SMI telemetry, abstract-socket locks, steady/wave standby
│   ├── gpu_scheduler.py               # Multi-node daemon, CLI, DAG, routing, failover, fast ls, TUI top
│   └── gpu_sandbox.py                 # Optional unprivileged Linux mount-namespace execution sandbox
├── config/
│   └── cluster_config.example.json    # Hot-reloadable heterogeneous pool/node configuration template
├── tests/
│   └── test_gpu_scheduler.py          # Unit + real Linux subprocess integration tests
├── prompts/
│   ├── AGENT_ONBOARDING_ZH.md         # Ready-to-use Chinese onboarding prompt for autonomous research agents
│   ├── AGENT_ONBOARDING_EN.md         # Ready-to-use English onboarding prompt for autonomous research agents
│   └── POD_BOOTSTRAP.md               # Pod initialization and dynamic scale-out commands
└── docs/
    ├── tech_report_en.tex / .pdf      # ICLR-formatted English technical report
    └── tech_report_zh.tex / .pdf      # ICLR-formatted Chinese technical report
```

## Quick Start

### 1. Pre-create the Shared Queue (on Submission Host)

```bash
export FSSCHED_QUEUE_DIR=/mnt/shared/user/fs_gpu_queue
mkdir -p "$FSSCHED_QUEUE_DIR"/{pending,running,done,failed,logs,status,cancel,control,invalid}
cp config/cluster_config.example.json "$FSSCHED_QUEUE_DIR/cluster_config.json"
```

### 2. Bootstrap Compute Pods (inside each Pod terminal)

```bash
N=N01
B=/mnt/shared/user/code/podqueue/src
export FSSCHED_QUEUE_DIR=/mnt/shared/user/fs_gpu_queue
tmux new-session -d -s "gpu_${N}" -c "$B" \
  "exec python -Bu '$B/gpu_scheduler.py' daemon --node '$N' --standby-mode wave"
```

### 3. Submit, Monitor, and Manage Jobs (from Submission Host)

```bash
S=/mnt/shared/user/code/podqueue/src/gpu_scheduler.py
export FSSCHED_QUEUE_DIR=/mnt/shared/user/fs_gpu_queue

# Live terminal dashboard & fast cluster status
python3 -B "$S" top
python3 -B "$S" ls
python3 -B "$S" ls --json

# Submit with pool, package constraints, soft affinity, dedup, retries, and DAG
python3 -B "$S" submit \
  --agent agent01 \
  --name eval_run_v1 \
  --pool pool_a \
  --require-pkg "diffusers>=0.27,transformers>=5.0" \
  --prefer-node N01 \
  --num-gpus 4 \
  --priority 60 \
  --est-min 30 \
  --retries 1 \
  --dedup-key "eval-run-v1" \
  --cwd /mnt/shared/user \
  --cmd "python -Bu eval.py"

# Hot-update node pool without restarting daemons
python3 -B "$S" set-node N01 --pool pool_b --image-group tf457_nodiff --tags pool_b,transformers4

# Reprioritize pending jobs in place (single job, batch, or entire workflow)
python3 -B "$S" set-priority <JOB_ID> 80
python3 -B "$S" reprioritize --workflow-id wf_eval_01 -p 80 --json

# Inspect, view logs, cancel, manually hand off, or prune stale nodes
python3 -B "$S" show <JOB_ID> --json
python3 -B "$S" logs <JOB_ID> -n 80
python3 -B "$S" cancel <JOB_ID>
python3 -B "$S" handoff N04 --clear-node
python3 -B "$S" prune-nodes --older-than 3600
```

## Running Tests

```bash
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
```

## License

Licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE) (from [the-shop/mitnc](https://github.com/the-shop/mitnc)).
