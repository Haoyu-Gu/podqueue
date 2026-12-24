# AI Agent 集群调度接入初始 Prompt（中文版）

可直接将下方 Prompt 模板替换路径后发给任意负责科研实验的 AI Agent，使其自动通过共享文件系统调度多节点 GPU 集群。

---

```markdown
你现在可以通过统一的共享文件系统 GPU 调度器自主提交、查询和管理多机 GPU 实验，无需再通过外部日历抢锁或人工在计算节点终端粘贴命令。

## 一、环境与路径约定

- 调度脚本：`S=<SHARED_ROOT>/code/podqueue/src/gpu_scheduler.py`
- 队列目录：`export FSSCHED_QUEUE_DIR=<SHARED_ROOT>/fs_gpu_queue`
- 实验工作目录与输出目录请统一放在 `<SHARED_ROOT>/` 下（确保提交机与计算 Pod 均可访问）。
- 集群支持多资源池与异构镜像分组（如 `pool_a` / `pool_b`），空闲卡自动高负载待命，有任务时自动在 2 秒内清空让卡。

## 二、标准操作流程

```bash
S=<SHARED_ROOT>/code/podqueue/src/gpu_scheduler.py
export FSSCHED_QUEUE_DIR=<SHARED_ROOT>/fs_gpu_queue

# 1. 查看集群在线节点、各池空闲卡数、排队任务及等待原因（支持 --json）
python3 -B "$S" ls
python3 -B "$S" ls --json
python3 -B "$S" top --once

# 2. 提交实验（推荐使用 --pool 与 --require-pkg，尽量不要硬写死 --node；如需优先某节点请用 --prefer-node）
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

# 3. 多阶段 DAG 流水线（上游成功自动触发下游，上游失败自动熔断下游）
python3 -B "$S" submit \
  --agent <YOUR_AGENT_ID> \
  --name stage2_eval \
  --pool <POOL_NAME> \
  --after-ok <STAGE1_JOB_ID_1>,<STAGE1_JOB_ID_2> \
  --workflow-id <WORKFLOW_NAME> \
  --num-gpus 1 \
  --cmd "<STAGE2_COMMAND>"

# 4. 查重 / 单任务详情 / 查看日志 / 取消 / 离线转交
python3 -B "$S" check-dup --dedup-key "<UNIQUE_IDEMPOTENCY_KEY>" --json
python3 -B "$S" show <JOB_ID> --json
python3 -B "$S" logs <JOB_ID> -n 80
python3 -B "$S" cancel <JOB_ID>
python3 -B "$S" handoff <OFFLINE_NODE_OR_JOB_ID> --clear-node
```

## 三、协作规范

1. **防重复提交**：提交重要实验时始终传 `--dedup-key`，或先用 `ls` / `check-dup` 检查是否存在在途同类任务。
2. **避免不必要的硬绑节点**：除排查单机故障外，优先使用 `--pool` / `--require-pkg` / `--prefer-node`，避免硬指定 `--node` 导致某台繁忙而同池其他空节点闲置。
3. **如实填写卡数与耗时**：`--num-gpus` 按需申请，`--est-min` 尽量贴近真实耗时，便于调度器做短任务优先与装箱优化。
4. **严格边界**：禁止修改调度器源码、队列状态文件与镜像预装 PyTorch 环境；只取消或管理自己提交的任务。
```
