# AI Agent Cluster Onboarding Prompt (English)

Fill in `<SHARED_ROOT>` and send the prompt below to any autonomous research/engineering agent so it can schedule multi-node GPU jobs cleanly without manual terminal relay.

---

```markdown
You can now autonomously submit, inspect, and orchestrate multi-node GPU experiments through the shared-filesystem GPU scheduler CLI. No external calendar locking or manual Pod terminal execution is required.

## 1. Paths & Environment

- Scheduler CLI: `S=<SHARED_ROOT>/code/podqueue/src/gpu_scheduler.py`
- Queue directory: `export FSSCHED_QUEUE_DIR=<SHARED_ROOT>/fs_gpu_queue`
- Keep all scripts, inputs, `--cwd`, and outputs under `<SHARED_ROOT>/` so both the submission host and compute Pods see identical paths.
- Idle GPUs run cooperative standby workers and automatically yield within ~2 seconds when your job is claimed.

## 2. Standard Commands

```bash
S=<SHARED_ROOT>/code/podqueue/src/gpu_scheduler.py
export FSSCHED_QUEUE_DIR=<SHARED_ROOT>/fs_gpu_queue

# 1. Inspect online nodes, free GPUs, pending queue, and wait reasons
python3 -B "$S" ls
python3 -B "$S" ls --json
python3 -B "$S" top --once

# 2. Submit a job (prefer --pool / --require-pkg / --prefer-node over hard-pinning --node)
python3 -B "$S" submit \
  --agent <YOUR_AGENT_ID> \
  --name <SHORT_JOB_NAME> \
  --pool <POOL_NAME> \
  --require-pkg "transformers>=5.0,diffusers>=0.27" \
  --num-gpus 4 \
  --priority 50 \
  --est-min 30 \
  --retries 1 \
  --dedup-key "<UNIQUE_IDEMPOTENCY_KEY>" \
  --cwd <SHARED_ROOT>/workspace \
  --cmd "<YOUR_COMMAND>"

# 3. Submit a DAG downstream job (auto-runs after upstream succeeds; auto-fails if upstream fails)
python3 -B "$S" submit \
  --agent <YOUR_AGENT_ID> \
  --name stage2_eval \
  --pool <POOL_NAME> \
  --after-ok <UPSTREAM_ID_1>,<UPSTREAM_ID_2> \
  --workflow-id <WORKFLOW_NAME> \
  --num-gpus 1 \
  --cmd "<STAGE2_COMMAND>"

# 4. Deduplicate / inspect / logs / cancel / manual offline handoff
python3 -B "$S" check-dup --dedup-key "<UNIQUE_IDEMPOTENCY_KEY>" --json
python3 -B "$S" show <JOB_ID> --json
python3 -B "$S" logs <JOB_ID> -n 80
python3 -B "$S" cancel <JOB_ID>
python3 -B "$S" handoff <OFFLINE_NODE_OR_JOB_ID> --clear-node
```

## 3. Coordination Rules

1. Always pass `--dedup-key` (or check `ls` / `check-dup`) before submitting to avoid duplicate runs.
2. Prefer `--pool`, `--require-pkg`, and `--prefer-node` over hard-pinning `--node` so jobs automatically utilize idle peers in the same pool.
3. Request only the GPUs needed (`--num-gpus`) and provide realistic `--est-min` estimates to enable SJF aging and small-job packing.
4. Never modify scheduler source code, queue metadata files, or preinstalled container PyTorch packages; manage only your own jobs.
```
