# Compute Pod Bootstrap & Dynamic Scale-Out Commands

Run once inside each compute Pod's terminal (supports NVIDIA `nvidia-smi` and Kunlunxin `xpu-smi` automatically via `--backend auto`).

## 1. Pre-create Queue Directories (Run Once on Submission Host)

Pre-creating the queue directories from the submission host ensures the unprivileged submitting user owns all subdirectories before root-based Pods start writing heartbeats:

```bash
export FSSCHED_QUEUE_DIR=/mnt/shared/user/fs_gpu_queue
mkdir -p "$FSSCHED_QUEUE_DIR"/{pending,running,done,failed,logs,status,cancel,control,invalid}
cp config/cluster_config.example.json "$FSSCHED_QUEUE_DIR/cluster_config.json"
```

## 2. Start Daemon on Any Node (`N01`, `N02`, ..., `N16`, Unlimited Dynamic Scale-Out)

Change `N=N01` to a unique ID per Pod (`N02`, `N03`, ...). Duplicate node IDs across distinct Pods are automatically rejected via kernel `boot_id` + `primary_ip` lease checks.

```bash
(set -e
N=N01
B=/mnt/shared/user/code/podqueue/src
export FSSCHED_QUEUE_DIR=/mnt/shared/user/fs_gpu_queue
export FSSCHED_CLUSTER=cluster_a
P=$(command -v python)
cd "$B"
command -v tmux >/dev/null
"$P" -B -c 'import torch, gpu_standby as s; devs = s.snapshot(); s.check_config(30, .80, 4096, "wave"); assert len(devs) == torch.cuda.device_count()'
"$P" -B gpu_scheduler.py stop 2>/dev/null || true
tmux new-session -d -s "gpu_${N}_$(date +%s)" -c "$B" \
  "exec '$P' -Bu '$B/gpu_scheduler.py' daemon --node '$N' --standby-mode wave"
sleep 2
"$P" -B gpu_scheduler.py ls
)
```

> Use `--standby-mode steady` for constant 80% VRAM / ~99% compute standby, `--standby-mode wave` for realistic breathing load profiles, or `--no-standby` to disable standby workers completely.

## 3. Check Whether a Pod Is Already Joined to the Cluster

```bash
python -B -c 'import glob,json,os; q=os.environ.get("FSSCHED_QUEUE_DIR","/mnt/shared/user/fs_gpu_queue"); b=open("/proc/sys/kernel/random/boot_id").read().strip(); hits=[d["node"] for f in sorted(glob.glob(q+"/status/node_*.json")) for d in [json.load(open(f))] if d.get("online") and d.get("boot")==b]; print("Registered as:", hits) if hits else print("Unregistered new Pod (boot="+b[:8]+")")'
```

## 4. Maintenance Commands (Run on Submission Host)

```bash
S=/mnt/shared/user/code/podqueue/src/gpu_scheduler.py
export FSSCHED_QUEUE_DIR=/mnt/shared/user/fs_gpu_queue

# Hot-update node pool/group without restarting Pods
python3 -B "$S" set-node N01 --pool pool_a --image-group tf51_diff027 --tags pool_a,diffusers

# Clean up old offline node status files
python3 -B "$S" prune-nodes --older-than 3600

# Live cluster TUI dashboard
python3 -B "$S" top
```
