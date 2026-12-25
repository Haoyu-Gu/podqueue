"""Zero-dependency shared-filesystem multi-node 8-GPU scheduler, Python 3.8+.

All queue transitions stay on one filesystem. A daemon claims tickets matching
its node/pool/image-group/package constraints and reserves devices. Each
launched job has a private supervisor that retains the device locks, owns the
process group, and publishes an attempt-specific receipt even if the daemon exits.
"""

import argparse
import datetime
import importlib.util
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import time
import uuid
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

try:
    from importlib import metadata as importlib_metadata
except ImportError:  # pragma: no cover
    importlib_metadata = None

import gpu_standby as sb

CLUSTER_NAME = os.environ.get("FSSCHED_CLUSTER", "default")
DEFAULT_QUEUE_DIR = os.environ.get("FSSCHED_QUEUE_DIR", "/mnt/shared/fs_gpu_queue")
HEARTBEAT_INTERVAL = 5.0
PEER_STALE_SECONDS = 30.0
OFFLINE_HANDOFF_SECONDS = 180.0
DEFAULT_MAX_HANDOFFS = 2
DEFAULT_MAX_RETRIES = 0
DEFAULT_RETRY_DELAY_SECONDS = 10
PACKING_DEFER_SECONDS = 6.0
PREFER_NODE_DEFER_SECONDS = 6.0
DEFAULT_PRIORITY = 50
JOB_CLEAR_TIMEOUT = 15.0
RESERVE_SECONDS = 900
PREEMPT_TIMEOUT = 120
CHECKPOINT_EXIT = 75
NODE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,16}$")
LABEL_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
DEDUP_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
PKG_SPEC_RE = re.compile(r"^(!)?([A-Za-z0-9_.-]+)(?:(==|!=|>=|<=|>|<)([A-Za-z0-9_.+-]+))?$")
DEFAULT_PROBE_PACKAGES = ("torch", "transformers", "diffusers", "torch_xmlir")
log = sb.log


def valid_node(value):
    if not isinstance(value, str) or not NODE_ID_RE.fullmatch(value):
        raise ValueError(f"Invalid node ID: {value!r}")
    return value


def is_valid_node(value):
    return isinstance(value, str) and bool(NODE_ID_RE.fullmatch(value))


def valid_label(value, field_name="label"):
    if not isinstance(value, str) or not LABEL_RE.fullmatch(value):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return value


def valid_dedup_key(value):
    if not isinstance(value, str) or not DEDUP_KEY_RE.fullmatch(value):
        raise ValueError(f"Invalid dedup key: {value!r}")
    return value


def parse_csv_items(raw_list, validator=None, field_name="item"):
    items = []
    seen = set()
    for entry in raw_list or []:
        parts = [p.strip() for p in str(entry).split(",")]
        if not parts or any(not p for p in parts):
            raise ValueError(f"Empty {field_name} in {entry!r}")
        for part in parts:
            if validator:
                part = validator(part)
            if part not in seen:
                seen.add(part)
                items.append(part)
    return items


def valid_pkg_spec(spec):
    if not isinstance(spec, str) or not PKG_SPEC_RE.fullmatch(spec):
        raise ValueError(f"Invalid package constraint: {spec!r}")
    neg, _name, op, _ver = PKG_SPEC_RE.fullmatch(spec).groups()
    if neg and op:
        raise ValueError(f"Negated package constraint cannot include version operator: {spec!r}")
    return spec


def parse_version_tuple(version_str):
    base = str(version_str).split("+", 1)[0]
    nums = [int(x) for x in re.findall(r"\d+", base)[:4]]
    return tuple(nums) if nums else (0,)


def compare_versions(installed, op, required):
    a = parse_version_tuple(installed)
    b = parse_version_tuple(required)
    n = max(len(a), len(b))
    a = a + (0,) * (n - len(a))
    b = b + (0,) * (n - len(b))
    if op == "==":
        return a == b
    if op == "!=":
        return a != b
    if op == ">=":
        return a >= b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    if op == "<":
        return a < b
    raise ValueError(f"Unsupported operator: {op!r}")


def probe_package_version(pkg_name):
    """Read-only package version probe without mutating the environment."""
    if importlib_metadata is not None:
        for candidate in (pkg_name, pkg_name.replace("_", "-"), pkg_name.replace("-", "_")):
            try:
                return importlib_metadata.version(candidate)
            except importlib_metadata.PackageNotFoundError:
                continue
            except Exception:
                continue
    try:
        spec = importlib.util.find_spec(pkg_name.replace("-", "_"))
    except (ImportError, ValueError, AttributeError):
        spec = None
    if spec is None:
        return None
    return "installed"


def get_primary_ip():
    """Return the primary non-loopback IPv4 address for diagnostics and lease checks."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, timeout=2)
        for token in out.split():
            if "." in token and not token.startswith("127."):
                return token
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def probe_node_env(extra_packages=()):
    packages = {}
    for pkg in list(DEFAULT_PROBE_PACKAGES) + list(extra_packages or ()):
        if pkg not in packages:
            packages[pkg] = probe_package_version(pkg)
    return {
        "python": platform.python_version(),
        "packages": packages,
    }


def infer_image_group_and_tags(env):
    pkgs = (env or {}).get("packages") or {}
    tf = pkgs.get("transformers")
    diff = pkgs.get("diffusers")
    tags = []
    tf_tag = "notf"
    if tf:
        parts = parse_version_tuple(tf)
        major = parts[0]
        minor = parts[1] if len(parts) > 1 else 0
        tf_tag = f"tf{major}{minor}"
        tags.append(f"transformers{major}")
    if diff:
        dparts = parse_version_tuple(diff)
        d_tag = f"diff{dparts[0]}{dparts[1] if len(dparts) > 1 else 0}"
        tags.append("diffusers")
    else:
        d_tag = "nodiff"
    return f"auto_{tf_tag}_{d_tag}", tags


def match_pkg_spec(spec, packages):
    m = PKG_SPEC_RE.fullmatch(spec)
    if not m:
        return False
    neg, name, op, required = m.groups()
    installed = packages.get(name)
    if installed is None and name.replace("-", "_") in packages:
        installed = packages.get(name.replace("-", "_"))
    if installed is None and name.replace("_", "-") in packages:
        installed = packages.get(name.replace("_", "-"))
    if neg:
        return installed is None
    if installed is None:
        return False
    if not op:
        return True
    if installed == "installed":
        return False
    return compare_versions(installed, op, required)


def node_matches_job(node_meta, job):
    """Return True if a node's pool/image_group/tags/packages satisfy all job constraints."""
    target_node = job.get("node")
    if target_node and target_node != node_meta.get("node"):
        return False
    req_pools = job.get("pool")
    if req_pools:
        allowed = [req_pools] if isinstance(req_pools, str) else list(req_pools)
        if node_meta.get("pool") not in allowed:
            return False
    req_groups = job.get("image_group")
    if req_groups:
        allowed = [req_groups] if isinstance(req_groups, str) else list(req_groups)
        if node_meta.get("image_group") not in allowed:
            return False
    req_tags = job.get("require_tags") or ()
    if req_tags:
        node_tags = set(node_meta.get("tags") or ())
        if not set(req_tags).issubset(node_tags):
            return False
    req_pkgs = job.get("require_pkgs") or ()
    if req_pkgs:
        packages = (node_meta.get("env") or {}).get("packages") or {}
        for spec in req_pkgs:
            if not match_pkg_spec(spec, packages):
                return False
    return True


def default_template_config_path():
    return Path(__file__).resolve().with_name("cluster_config.json")


def load_cluster_config(config_path):
    """Load cluster_config.json if present; fallback to sibling template if queue config absent."""
    candidates = [config_path]
    tpl = default_template_config_path()
    if tpl != config_path:
        candidates.append(tpl)
    for path in candidates:
        if path is None:
            continue
        try:
            data = read_json(path)
            if isinstance(data, dict):
                return data, path
        except (FileNotFoundError, OSError, ValueError, RecursionError):
            continue
    return {"cluster": CLUSTER_NAME, "pools": {}, "nodes": {}}, config_path


def resolve_node_profile(node_id, config, env, cli_pool=None, cli_image_group=None, cli_tags=None):
    node_cfg = (config.get("nodes") or {}).get(node_id) or {}
    inferred_group, inferred_tags = infer_image_group_and_tags(env)
    pool = node_cfg.get("pool") or cli_pool or "default"
    image_group = node_cfg.get("image_group") or cli_image_group or inferred_group
    if "tags" in node_cfg and isinstance(node_cfg["tags"], list):
        tags = list(node_cfg["tags"])
    elif cli_tags:
        tags = list(cli_tags)
    else:
        tags = list(inferred_tags)
    return pool, image_group, sorted(set(tags))


def parse_dep_ids(raw_list):
    return parse_csv_items(raw_list, validator=valid_id, field_name="dependency ID")


def all_deps(job):
    out = []
    for key in ("after_ok", "after_any", "after_fail"):
        val = job.get(key)
        if isinstance(val, list):
            for dep in val:
                if isinstance(dep, str):
                    out.append(dep)
    return out


def dep_exists(dirs, dep):
    return (
        exists(dirs["control"] / f"{dep}.id")
        or exists(dirs["pending"] / f"{dep}.json")
        or exists(dirs["done"] / f"{dep}.json")
        or exists(dirs["failed"] / f"{dep}.json")
        or any(dirs["running"].glob(f"*.{dep}.json"))
    )


def check_no_cycle(dirs, new_jid, new_deps):
    if new_jid in new_deps:
        raise ValueError(f"Job {new_jid} cannot depend on itself")
    graph = {}
    for folder in (dirs["pending"], dirs["running"]):
        for path in folder.glob("*.json"):
            if path.name.startswith("."):
                continue
            try:
                job = read_json(path)
            except (FileNotFoundError, ValueError, RecursionError, OSError):
                continue
            jid = job.get("job_id")
            if isinstance(jid, str):
                graph[jid] = set(all_deps(job))
    graph[new_jid] = set(new_deps)
    state = {}  # 1 = visiting, 2 = visited
    stack = [(new_jid, iter(graph.get(new_jid, ())))]
    state[new_jid] = 1
    while stack:
        node, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            state[node] = 2
            stack.pop()
            continue
        st = state.get(nxt, 0)
        if st == 1:
            raise ValueError(f"Dependency cycle detected involving {nxt}")
        if st == 0 and nxt in graph:
            state[nxt] = 1
            stack.append((nxt, iter(graph[nxt])))


def dep_state(dirs, job):
    """Evaluate DAG dependencies for a pending job."""
    waiting = []
    for dep in job.get("after_ok") or ():
        if exists(dirs["failed"] / f"{dep}.json"):
            return "fail", f"dependency {dep} failed"
        if not exists(dirs["done"] / f"{dep}.json"):
            waiting.append(f"ok:{dep}")
    for dep in job.get("after_any") or ():
        if not (exists(dirs["done"] / f"{dep}.json") or exists(dirs["failed"] / f"{dep}.json")):
            waiting.append(f"any:{dep}")
    for dep in job.get("after_fail") or ():
        if exists(dirs["done"] / f"{dep}.json"):
            return "fail", f"dependency {dep} succeeded (after-fail skipped)"
        if not exists(dirs["failed"] / f"{dep}.json"):
            waiting.append(f"fail:{dep}")
    if waiting:
        return "wait", ",".join(waiting)
    return "ready", ""


def fail_pending_dep(dirs, jid, reason):
    """Atomically transition pending -> failed via private staging."""
    target = dirs["failed"] / (jid + ".json")
    if exists(target):
        return False
    staging = dirs["control"] / f"{jid}.{uuid.uuid4().hex}.failing"
    try:
        os.rename(dirs["pending"] / target.name, staging)
    except FileNotFoundError:
        return False
    try:
        job = read_json(staging)
        finished(job, -2, reason)
        atomic_write_json(staging, job)
        os.rename(staging, target)
    except Exception:
        if exists(staging) and not exists(target):
            try:
                os.rename(staging, dirs["pending"] / target.name)
            except OSError:
                pass
        raise
    log(f"{jid} -> failed ({reason})")
    return True


def now_bj():
    tz = datetime.timezone(datetime.timedelta(hours=8))
    return datetime.datetime.now(tz).isoformat(timespec="seconds")


def ensure_queue_dirs(root):
    dirs = {"root": root}
    for name in (
        "pending",
        "running",
        "done",
        "failed",
        "logs",
        "status",
        "cancel",
        "control",
        "invalid",
    ):
        dirs[name] = root / name
        dirs[name].mkdir(parents=True, exist_ok=True)
    return dirs


def exists(path):
    try:
        path.stat()
        return True
    except FileNotFoundError:
        return False


def atomic_write_json(path, data, exclusive=False):
    """Publish a complete file. New tickets never replace another writer."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    stream = tmp.open("x", encoding="utf-8")
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        if exclusive:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected an object")
    return value


def valid_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[\w-]{1,128}", value):
        raise ValueError("Invalid job ID")
    return value


def number(value, low=0, high=10**12):
    return type(value) in (float, int) and low <= value <= high and math.isfinite(value)


def mask(value, valid_gpus=None):
    allowed = set(valid_gpus) if valid_gpus is not None else set(range(16))
    return (
        isinstance(value, list)
        and all(type(i) is int and i in allowed for i in value)
        and len(set(value)) == len(value)
    )


def validate(job, jid):
    cmd = job.get("cmd")
    env = job.get("env", {})
    pref = job.get("preferred_gpus")
    count = job.get("num_gpus")

    def string(s):
        return isinstance(s, str) and "\0" not in s

    def dep_list(key):
        val = job.get(key)
        if val is None:
            return True
        return isinstance(val, list) and all(
            isinstance(x, str) and re.fullmatch(r"[\w-]{1,128}", x) and x != jid for x in val
        )

    def label_or_list(key):
        val = job.get(key)
        if val is None:
            return True
        if isinstance(val, str):
            return bool(LABEL_RE.fullmatch(val))
        return isinstance(val, list) and all(
            isinstance(x, str) and bool(LABEL_RE.fullmatch(x)) for x in val
        )

    def pkg_list(key):
        val = job.get(key)
        if val is None:
            return True
        if not isinstance(val, list):
            return False
        for item in val:
            if not isinstance(item, str) or not PKG_SPEC_RE.fullmatch(item):
                return False
            neg, _, op, _ = PKG_SPEC_RE.fullmatch(item).groups()
            if neg and op:
                return False
        return True

    wf = job.get("workflow_id")
    dkey = job.get("dedup_key")
    max_ho = job.get("max_handoffs", DEFAULT_MAX_HANDOFFS)
    ho_cnt = job.get("handoff_count", 0)
    ho_hist = job.get("handoff_history")
    max_rt = job.get("max_retries", DEFAULT_MAX_RETRIES)
    rt_cnt = job.get("retry_count", 0)
    rt_delay = job.get("retry_delay_sec", DEFAULT_RETRY_DELAY_SECONDS)
    rt_hist = job.get("retry_history")
    nb_ts = job.get("not_before_ts", 0)
    if not (
        valid_id(jid) == job.get("job_id")
        and type(count) is int
        and 1 <= count <= 16
        and (pref is None or (mask(pref) and len(pref) == count))
        and (job.get("node") is None or is_valid_node(job.get("node")))
        and (job.get("prefer_node") is None or is_valid_node(job.get("prefer_node")))
        and label_or_list("pool")
        and label_or_list("image_group")
        and label_or_list("require_tags")
        and pkg_list("require_pkgs")
        and (dkey is None or (isinstance(dkey, str) and bool(DEDUP_KEY_RE.fullmatch(dkey))))
        and type(max_ho) is int
        and 0 <= max_ho <= 10
        and type(ho_cnt) is int
        and 0 <= ho_cnt <= 10
        and (ho_hist is None or (isinstance(ho_hist, list) and all(isinstance(x, dict) for x in ho_hist)))
        and type(max_rt) is int
        and 0 <= max_rt <= 10
        and type(rt_cnt) is int
        and 0 <= rt_cnt <= 10
        and number(rt_delay, 0, 3600)
        and number(nb_ts)
        and (rt_hist is None or (isinstance(rt_hist, list) and all(isinstance(x, dict) for x in rt_hist)))
        and number(job.get("created_ts"))
        and type(job.get("priority")) is int
        and number(job.get("estimated_minutes", 30), 1)
        and number(job.get("timeout_minutes", 0))
        and all(type(job.get(k, False)) is bool for k in ("preempt", "preemptible", "resume"))
        and (job.get("blocked_by") is None or valid_id(job["blocked_by"]) != jid)
        and all(dep_list(k) for k in ("after_ok", "after_any", "after_fail"))
        and (wf is None or (isinstance(wf, str) and re.fullmatch(r"[\w-]{0,64}", wf)))
        and string(job.get("cwd", ""))
        and string(job.get("name", ""))
        and string(job.get("agent", ""))
        and isinstance(env, dict)
        and all(k and "=" not in k and string(k) and string(v) for k, v in env.items())
        and (
            (string(cmd) and cmd.strip())
            or (isinstance(cmd, list) and cmd and all(map(string, cmd)) and cmd[0])
        )
    ):
        raise ValueError("Invalid job fields")
    json.dumps(job, ensure_ascii=False, allow_nan=False).encode("utf-8")


def order(job, now):
    created = job["created_ts"]
    cost = job.get("estimated_minutes", 30) - max(0, now - created) / 60
    return (-job["priority"], not job.get("resume", False), cost, created, job["job_id"])


def quarantine(path, exc):
    target = path.parent.parent / "invalid" / (uuid.uuid4().hex + ".json")
    try:
        os.rename(path, target)
        log(f"Quarantined {path.name} as {target.name}: {exc}")
    except FileNotFoundError:
        pass


def list_pending_jobs(pending_dir, now=None, readonly=False):
    items = []
    now = time.time() if now is None else now
    for path in pending_dir.glob("*.json"):
        if path.name.startswith("."):
            continue
        try:
            job = read_json(path)
            validate(job, path.stem)
            if job.get("status") != "pending":
                raise ValueError("Expected pending ticket")
            items.append((path, job))
        except FileNotFoundError:
            continue
        except (ValueError, RecursionError) as exc:
            if not readonly:
                quarantine(path, exc)
        except OSError as exc:
            log(f"Cannot read {path.name}: {exc}")
    return sorted(items, key=lambda item: order(item[1], now))


def load_peer_statuses(status_dir, self_node, now_ts):
    peers = []
    for path in sorted(status_dir.glob("node_*.json")):
        if path.name.startswith("."):
            continue
        node = path.stem[len("node_") :]
        if not is_valid_node(node) or node == self_node:
            continue
        try:
            peer = read_json(path)
            if (
                peer.get("node") == node
                and peer.get("online", True)
                and number(peer.get("updated_ts"))
                and -5 <= now_ts - peer["updated_ts"] <= PEER_STALE_SECONDS
                and mask(peer.get("available_gpus"))
                and number(peer.get("busy_gpu_count"), 0, 16)
                and isinstance(peer.get("active_jobs", []), list)
                and all(isinstance(entry, dict) for entry in peer.get("active_jobs", []))
            ):
                peers.append(peer)
        except (OSError, ValueError, RecursionError):
            continue
    return peers


def choose_gpus(job, available_gpus):
    pref = job.get("preferred_gpus")
    if pref:
        return sorted(pref) if set(pref) <= set(available_gpus) else None
    n = job["num_gpus"]
    return sorted(available_gpus)[:n] if len(available_gpus) >= n else None


def should_defer_for_prefer_node(job, self_node, peers, now_ts):
    """Soft affinity: defer briefly if the preferred node is online, compatible, and can run it."""
    pref = job.get("prefer_node")
    if (
        not pref
        or pref == self_node
        or job.get("node")
        or now_ts - job["created_ts"] >= PREFER_NODE_DEFER_SECONDS
    ):
        return False
    for peer in peers:
        if (
            peer.get("node") == pref
            and node_matches_job(peer, job)
            and not peer.get("reserved_for")
            and choose_gpus(job, peer["available_gpus"])
        ):
            return True
    return False


def should_defer_for_packing(job, local_available, local_busy_count, peers, now_ts, node_gpu_count=8):
    if (
        job.get("node")
        or job["num_gpus"] > max(1, node_gpu_count // 2)
        or now_ts - job["created_ts"] >= PACKING_DEFER_SECONDS
    ):
        return False
    return any(
        node_matches_job(peer, job)
        and peer["busy_gpu_count"] > local_busy_count
        and not peer.get("reserved_for")
        and choose_gpus(job, peer["available_gpus"])
        for peer in peers
    )


def reserve_node(dirs, self_meta, jobs, available, peers, now, node_gpu_count=8):
    """Pin the highest-ranked eligible full-node reservation among compatible nodes."""
    node = self_meta["node"]
    for _, job in jobs:
        if job["num_gpus"] < node_gpu_count or now - job["created_ts"] < RESERVE_SECONDS:
            continue
        if not node_matches_job(self_meta, job):
            continue
        sizes = {node: len(available)}
        for p in peers:
            if node_matches_job(p, job):
                sizes[p["node"]] = len(p["available_gpus"])
        path = dirs["control"] / (job["job_id"] + ".reserve")
        target = job.get("node") or min(sizes, key=lambda n: (-sizes[n], n))
        if not exists(path):
            try:
                atomic_write_json(path, {"node": target, "time": now}, exclusive=True)
            except FileExistsError:
                pass
        try:
            saved = read_json(path)
            target = saved["node"]
            if not is_valid_node(target) or not number(saved.get("time")):
                raise ValueError("Invalid reservation")
            if (
                not job.get("node")
                and target not in sizes
                and now - saved["time"] > PEER_STALE_SECONDS
            ):
                target = node
                atomic_write_json(path, {"node": node, "time": now})
        except (KeyError, ValueError, RecursionError) as exc:
            quarantine(path, exc)
            continue
        if target == node:
            return job["job_id"]
        continue
    return None


def proc_info(pid):
    """Return process state, parent, group and Linux start ticks."""
    try:
        text = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
        return text[0], int(text[1]), int(text[2]), int(text[19])
    except (FileNotFoundError, ProcessLookupError):
        return None


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def identity_matches(job):
    if job["boot"] != boot_id() or job["host"] != socket.gethostname():
        return False
    pid = job["pid"]
    info = proc_info(pid)
    if not info or info[0] == b"Z" or info[2:] != (pid, job["start_ticks"]):
        return False
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return args[-2:] == [b"_supervise", job["attempt"].encode()]


def managed_masks(active_jobs):
    roots = {r.job["pid"]: set(r.gpus) for r in active_jobs.values() if r.phase == "running"}
    if not roots or sys.platform != "linux":
        return roots
    children = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            pid = int(name)
            try:
                info = proc_info(pid)
            except (OSError, IndexError, ValueError):
                continue
            if info:
                children.setdefault(info[1], []).append(pid)
    stack = list(roots)
    while stack:
        parent = stack.pop()
        for pid in children.get(parent, ()):
            if pid not in roots:
                roots[pid] = roots[parent]
                stack.append(pid)
    return roots


def receipt(dirs, attempt):
    return dirs["control"] / (attempt + ".result")


def preempt_file(dirs, attempt):
    return dirs["control"] / (attempt + ".preempt")


def abort_file(dirs, attempt):
    return dirs["control"] / (attempt + ".abort")


def node_offline_age(dirs, node_id, now_ts):
    """Return seconds since node_id was last seen online, or None if online/fresh."""
    path = dirs["status"] / f"node_{node_id}.json"
    try:
        info = read_json(path)
    except FileNotFoundError:
        return float("inf")
    except (OSError, ValueError, RecursionError):
        return None
    updated_ts = info.get("updated_ts")
    if not number(updated_ts):
        return None
    age = now_ts - updated_ts
    if not info.get("online", True):
        return max(age, OFFLINE_HANDOFF_SECONDS) if age >= 15.0 else None
    if age > PEER_STALE_SECONDS:
        return age
    return None


def handoff_running_ticket(dirs, running_path, dead_node, reason, clear_node=False):
    """Atomically hand off one running ticket from an offline node.

    If a valid attempt receipt already exists, archive directly to done/failed.
    Otherwise mark the old attempt aborted and requeue to pending (up to max_handoffs).
    Returns (outcome, job_id) where outcome is 'requeued', 'done', 'failed', or 'skipped'.
    """
    node_prefix, sep, jid = running_path.stem.partition(".")
    if not sep or node_prefix != dead_node:
        return "skipped", None
    staging = dirs["control"] / f"{jid}.{uuid.uuid4().hex}.handoff"
    try:
        os.rename(running_path, staging)
    except FileNotFoundError:
        return "skipped", jid
    try:
        job = read_json(staging)
        validate(job, jid)
        old_attempt = job.get("attempt")
        # 1. If the job actually finished right before the node went offline, honor its receipt.
        if isinstance(old_attempt, str) and re.fullmatch("[a-f0-9]{32}", old_attempt):
            try:
                res = read_json(receipt(dirs, old_attempt))
                if (
                    res.get("attempt") == old_attempt
                    and "finish_reason" in res
                    and type(res.get("exit_code")) is int
                ):
                    code, freason = res["exit_code"], res["finish_reason"]
                    finished(job, code, freason)
                    status = job["status"]
                    atomic_write_json(staging, job)
                    os.rename(staging, dirs[status] / f"{jid}.json")
                    log(f"Handoff recovered completed receipt: {jid} -> {status} (rc={code})")
                    return status, jid
            except (FileNotFoundError, ValueError, RecursionError):
                pass
            # Signal zombie supervisor to stop if the offline node later comes back.
            try:
                abort_file(dirs, old_attempt).touch()
            except OSError:
                pass

        # 2. Honor pending cancellation.
        if exists(dirs["cancel"] / jid):
            finished(job, -15, f"cancelled while node {dead_node} offline")
            atomic_write_json(staging, job)
            os.rename(staging, dirs["failed"] / f"{jid}.json")
            log(f"Handoff cancelled {jid} from offline node {dead_node}")
            return "failed", jid

        # 3. Requeue if within max_handoffs, else fail cleanly.
        max_ho = job.get("max_handoffs", DEFAULT_MAX_HANDOFFS)
        ho_cnt = job.get("handoff_count", 0)
        history = list(job.get("handoff_history") or [])
        history.append({"from_node": dead_node, "at": now_bj(), "reason": reason})
        if ho_cnt < max_ho:
            for key in (
                "pid",
                "start_ticks",
                "assigned_node",
                "assigned_gpus",
                "assigned_pool",
                "assigned_image_group",
                "host",
                "boot",
                "attempt",
                "started_ts",
                "started_at",
            ):
                job.pop(key, None)
            if clear_node:
                job["node"] = None
            job.update(
                status="pending",
                resume=True,
                handoff_count=ho_cnt + 1,
                handoff_history=history,
            )
            atomic_write_json(staging, job)
            os.rename(staging, dirs["pending"] / f"{jid}.json")
            log(
                f"Handed off {jid} from offline node {dead_node} -> pending "
                f"(handoff {ho_cnt + 1}/{max_ho})"
            )
            return "requeued", jid

        finished(job, -1, f"node {dead_node} offline; max handoffs ({max_ho}) reached")
        job["handoff_history"] = history
        atomic_write_json(staging, job)
        os.rename(staging, dirs["failed"] / f"{jid}.json")
        log(f"Handoff exhausted for {jid} from offline node {dead_node} -> failed")
        return "failed", jid
    except Exception:
        if exists(staging) and not exists(running_path):
            try:
                os.rename(staging, running_path)
            except OSError:
                pass
        raise


def sweep_offline_handoffs(dirs, self_node, now_ts, handoff_timeout=OFFLINE_HANDOFF_SECONDS):
    """Scan running/ for jobs stranded on nodes offline longer than handoff_timeout."""
    if handoff_timeout <= 0:
        return []
    outcomes = []
    offline_cache = {}
    for path in sorted(dirs["running"].glob("*.json")):
        if path.name.startswith("."):
            continue
        node, sep, _jid = path.stem.partition(".")
        if not sep or node == self_node or not is_valid_node(node):
            continue
        if node not in offline_cache:
            offline_cache[node] = node_offline_age(dirs, node, now_ts)
        age = offline_cache[node]
        if age is None or age < handoff_timeout:
            continue
        reason = f"node {node} offline for {int(age)}s" if math.isfinite(age) else f"node {node} status missing"
        try:
            outcome, jid = handoff_running_ticket(dirs, path, node, reason)
            if outcome != "skipped":
                outcomes.append((outcome, jid, node))
        except (OSError, ValueError, RecursionError) as exc:
            log(f"Deferred handoff for {path.name}: {exc}")
    return outcomes


def run_payload(job, dirs):
    """Only the live supervisor can signal the process group that it created."""
    jid = job["job_id"]
    cancel = dirs["cancel"] / jid
    abort = abort_file(dirs, job["attempt"])
    request = preempt_file(dirs, job["attempt"])
    env = dict(os.environ, **job.get("env", {}))
    csv = ",".join(map(str, job["assigned_gpus"]))
    env.update(
        CUDA_VISIBLE_DEVICES=csv,
        FSSCHED_CLUSTER=CLUSTER_NAME,
        FSSCHED_NODE=job["assigned_node"],
        FSSCHED_JOB_ID=jid,
        FSSCHED_ASSIGNED_GPUS=csv,
        FSSCHED_RESUME=str(int(job.get("resume", False))),
        FSSCHED_PREEMPT_FILE=str(request),
    )
    if job.get("assigned_pool"):
        env["FSSCHED_POOL"] = str(job["assigned_pool"])
    if job.get("assigned_image_group"):
        env["FSSCHED_IMAGE_GROUP"] = str(job["assigned_image_group"])
    cmd = job["cmd"]
    if isinstance(cmd, str):
        cmd = ["bash", "-c", cmd]
    sb.subreaper()
    if exists(cancel):
        return -15, "cancelled before start"
    if exists(abort):
        return -15, "aborted by offline handoff"
    minutes = job.get("timeout_minutes", 0)
    deadline = time.monotonic() + minutes * 60 if minutes else float("inf")
    print(
        f"=== {now_bj()} {jid} cluster={CLUSTER_NAME} node={job['assigned_node']} "
        f"pool={job.get('assigned_pool', '')} GPUs={csv} resume={env['FSSCHED_RESUME']} ==="
    )
    proc = subprocess.Popen(
        cmd, cwd=job.get("cwd") or None, env=env, stdin=subprocess.DEVNULL, start_new_session=True
    )
    try:
        while proc.poll() is None:
            if time.monotonic() >= deadline:
                return -9, "timeout"
            try:
                if exists(cancel):
                    return -15, "cancelled"
                if exists(abort):
                    return -15, "aborted by offline handoff"
            except OSError as exc:
                log(f"Cancel check delayed: {exc}")
            time.sleep(0.2)
        return proc.returncode, "exited"
    finally:
        sb.drain_group(proc)


def supervise(attempt):
    if sys.stdin.buffer.read(1) != b"1":
        return
    path = Path(os.environ["FSSCHED_RUNNING_PATH"])
    root = path.parent.parent
    dirs = {n: root / n for n in ("control", "cancel")}
    try:
        job = read_json(path)
        if job["attempt"] != attempt or job["pid"] != os.getpid() or not identity_matches(job):
            raise ValueError("Supervisor identity mismatch")
        code, reason = run_payload(job, dirs)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        code, reason = -1, f"launch error: {exc}"
    result = {
        "attempt": attempt,
        "exit_code": code,
        "finish_reason": reason,
        "finished_ts": time.time(),
    }
    while True:
        try:
            atomic_write_json(receipt(dirs, attempt), result)
            return
        except OSError as exc:
            log(f"Retrying receipt: {exc}")
            time.sleep(1)


@dataclass
class Ticket:
    job: dict
    path: Path
    gpus: list
    phase: str = "clearing"
    stack: ExitStack = field(default_factory=ExitStack)
    locks: list = field(default_factory=list)
    clear: int = 0
    since: float = 0
    deadline: float = 0
    proc: object = None
    victims: tuple = ()
    resume_phase: str = ""

    @property
    def jid(self):
        return self.job["job_id"]

    def acquire(self, now):
        self.locks = self.stack.enter_context(sb.reserve(self.gpus))
        self.phase = "clearing"
        self.since = now
        self.deadline = now + JOB_CLEAR_TIMEOUT


def preemption_plan(job, available, running):
    if not job.get("preempt"):
        return None
    eligible = [
        r
        for r in running
        if r.phase == "running" and r.job.get("preemptible") and r.job["priority"] < job["priority"]
    ]
    options = []
    for n in range(1, len(eligible) + 1):
        for group in combinations(eligible, n):
            extra = {i for r in group for i in r.gpus}
            chosen = choose_gpus(job, set(available) | extra)
            if chosen:
                key = (max(r.job["priority"] for r in group), n, len(extra))
                options.append((key, chosen, group))
    return min(options, key=lambda row: row[0])[1:] if options else None


def finished(job, code, reason):
    job.update(
        status="done" if code == 0 else "failed",
        exit_code=code,
        finish_reason=reason,
        finished_at=now_bj(),
        finished_ts=time.time(),
    )


class Scheduler:
    def __init__(
        self,
        node,
        dirs,
        pool,
        no_standby,
        config_path=None,
        cli_pool=None,
        cli_image_group=None,
        cli_tags=None,
        node_env=None,
        primary_ip=None,
        handoff_timeout=OFFLINE_HANDOFF_SECONDS,
    ):
        self.node, self.dirs, self.pool = node, dirs, pool
        self.no_standby = no_standby
        self.handoff_timeout = handoff_timeout
        self.next_handoff_sweep = 0
        self.config_path = config_path or (dirs["root"] / "cluster_config.json")
        self.cli_pool = cli_pool
        self.cli_image_group = cli_image_group
        self.cli_tags = list(cli_tags or ())
        self.node_env = node_env if node_env is not None else probe_node_env()
        self.primary_ip = primary_ip if primary_ip is not None else get_primary_ip()
        self._config_mtime = None
        self.pool_name = "default"
        self.image_group = "auto"
        self.tags = []
        self.refresh_profile(force=True)

        self.jobs = {}
        self.recovered = False
        self.next_hb = 0
        self.devices = None
        self.external = set()
        self.reserved_for = None
        self.blocked = set()
        self.last_sample = -float("inf")

    def refresh_profile(self, force=False):
        try:
            mtime = self.config_path.stat().st_mtime
        except OSError:
            mtime = None
        if not force and mtime == self._config_mtime:
            return
        self._config_mtime = mtime
        cfg, _ = load_cluster_config(self.config_path)
        new_pool, new_group, new_tags = resolve_node_profile(
            self.node,
            cfg,
            self.node_env,
            cli_pool=self.cli_pool,
            cli_image_group=self.cli_image_group,
            cli_tags=self.cli_tags,
        )
        if (new_pool, new_group, new_tags) != (self.pool_name, self.image_group, self.tags):
            self.pool_name, self.image_group, self.tags = new_pool, new_group, new_tags
            self.next_hb = 0
            log(
                f"Node {self.node} profile: pool={self.pool_name} "
                f"image_group={self.image_group} tags={self.tags}"
            )

    def ensure_probed_packages(self, req_pkgs):
        if not req_pkgs:
            return
        pkgs = self.node_env.setdefault("packages", {})
        for spec in req_pkgs:
            m = PKG_SPEC_RE.fullmatch(spec)
            if not m:
                continue
            name = m.group(2)
            if name not in pkgs:
                pkgs[name] = probe_package_version(name)

    def node_meta(self):
        return {
            "node": self.node,
            "pool": self.pool_name,
            "image_group": self.image_group,
            "tags": list(self.tags),
            "env": self.node_env,
        }

    def cancelled(self, jid):
        return exists(self.dirs["cancel"] / jid)

    def recover(self):
        for path in self.dirs["running"].glob("*.json"):
            if path.name.startswith("."):
                continue
            node, sep, jid = path.stem.partition(".")
            if sep and node != self.node:
                continue
            if jid in self.jobs:
                continue
            try:
                job = read_json(path)
                if not sep:
                    if job.get("node") == self.node:
                        log(f"Legacy job {path.name}: preserve allocation until verified")
                        ids = job.get("assigned_gpus")
                        self.blocked.update(ids if mask(ids) and ids else sb.GPUS)
                    continue
                validate(job, jid)
                state = job["status"]
                if state in ("pending", "done", "failed"):
                    self.jobs[jid] = Ticket(job, path, [], phase="archive")
                    continue
                ids = job["assigned_gpus"]
                if (
                    job["assigned_node"] != self.node
                    or not mask(ids)
                    or len(ids) != job["num_gpus"]
                    or not re.fullmatch("[a-f0-9]{32}", job["attempt"])
                ):
                    raise ValueError("Invalid assignment")
                if state == "launching":
                    self.jobs[jid] = Ticket(job, path, ids, phase="archive")
                    finished(job, -1, "interrupted before launch")
                elif (
                    state == "running"
                    and type(job["pid"]) is int
                    and job["pid"] > 0
                    and type(job["start_ticks"]) is int
                    and job["boot"]
                    and job["host"]
                ):
                    r = Ticket(job, path, ids, phase="running")
                    if not identity_matches(job):
                        self.collect(r)
                    self.jobs[jid] = r
                else:
                    raise ValueError("Invalid running state")
            except (ValueError, KeyError, TypeError, RecursionError) as exc:
                quarantine(path, exc)
            except FileNotFoundError:
                continue
        for victim in self.jobs.values():
            if victim.phase == "running":
                request = preempt_file(self.dirs, victim.job["attempt"])
                try:
                    challenger = valid_id(read_json(request).get("challenger"))
                    owner = self.jobs.get(challenger)
                    if not owner or owner.phase != "draining":
                        self.withdraw(victim, challenger)
                except FileNotFoundError:
                    pass
                except (ValueError, RecursionError) as exc:
                    quarantine(request, exc)
        self.recovered = True

    def archive(self, r):
        for victim_id in r.victims:
            victim = self.jobs.get(victim_id)
            if victim and victim.phase == "running":
                self.withdraw(victim, r.jid)
        status = r.job["status"]
        if status == "pending" and self.cancelled(r.jid):
            finished(r.job, -15, "cancelled before restart")
            status = "failed"
        target = self.dirs[status] / (r.jid + ".json")
        if exists(r.path):
            atomic_write_json(r.path, r.job)
            os.rename(r.path, target)
        elif not exists(target):
            raise FileNotFoundError(f"Lost queue entry: {r.jid}")
        r.stack.close()
        self.jobs.pop(r.jid)
        self.next_hb = 0
        log(f"{r.jid} -> {status} {r.job.get('finish_reason', '')}")

    def collect(self, r):
        job = r.job
        try:
            result = read_json(receipt(self.dirs, job["attempt"]))
            if (
                result.get("attempt") != job["attempt"]
                or "finish_reason" not in result
                or type(result.get("exit_code")) is not int
            ):
                raise ValueError("Mismatched receipt")
            code, reason = result["exit_code"], result["finish_reason"]
        except (FileNotFoundError, ValueError, RecursionError):
            code, reason = -1, "supervisor identity lost, no receipt"
        if code != 0 and self.cancelled(r.jid):
            code, reason = -15, "cancelled"
        if code == CHECKPOINT_EXIT and job.get("preemptible"):
            try:
                path = preempt_file(self.dirs, job["attempt"])
                try:
                    request = read_json(path)
                except FileNotFoundError:
                    request = read_json(path.with_suffix(".withdrawn"))
                challenger = valid_id(request["challenger"])
                if request["victim"] == job["attempt"] and request["priority"] > job["priority"]:
                    for key in (
                        "pid",
                        "start_ticks",
                        "assigned_node",
                        "assigned_gpus",
                        "assigned_pool",
                        "assigned_image_group",
                        "host",
                        "boot",
                        "attempt",
                        "started_ts",
                        "started_at",
                    ):
                        job.pop(key, None)
                    job.update(status="pending", resume=True, blocked_by=challenger)
                    r.phase = "archive"
                    return
            except (FileNotFoundError, ValueError, KeyError, TypeError, RecursionError):
                pass
        max_rt = job.get("max_retries", DEFAULT_MAX_RETRIES)
        rt_cnt = job.get("retry_count", 0)
        if (
            code != 0
            and not self.cancelled(r.jid)
            and reason not in ("timeout", "cancelled", "cancelled before start", "aborted by offline handoff")
            and rt_cnt < max_rt
        ):
            delay = job.get("retry_delay_sec", DEFAULT_RETRY_DELAY_SECONDS) * (2 ** rt_cnt)
            hist = list(job.get("retry_history") or [])
            hist.append({"attempt": job.get("attempt"), "exit_code": code, "reason": reason, "at": now_bj()})
            for key in (
                "pid",
                "start_ticks",
                "assigned_node",
                "assigned_gpus",
                "assigned_pool",
                "assigned_image_group",
                "host",
                "boot",
                "attempt",
                "started_ts",
                "started_at",
            ):
                job.pop(key, None)
            job.update(
                status="pending",
                resume=True,
                retry_count=rt_cnt + 1,
                retry_history=hist,
                not_before_ts=time.time() + delay,
            )
            log(f"{r.jid} failed (rc={code}); scheduling retry {rt_cnt + 1}/{max_rt} in {delay}s")
            r.phase = "archive"
            return
        finished(job, code, reason)
        r.phase = "archive"

    def launch(self, r):
        job = r.job
        job.update(
            assigned_node=self.node,
            assigned_gpus=r.gpus,
            assigned_pool=self.pool_name,
            assigned_image_group=self.image_group,
            attempt=uuid.uuid4().hex,
            host=socket.gethostname(),
            boot=boot_id(),
            status="launching",
        )
        atomic_write_json(r.path, job)
        if self.cancelled(r.jid) or time.monotonic() >= r.deadline or sb.active("stop"):
            self.abort(r, "cancelled or expired before launch")
            return
        if any(sb.active(f"worker.{i}") for i in r.gpus):
            r.clear = 0
            return
        log_path = self.dirs["logs"] / (r.jid + ".log")
        with log_path.open("ab") as stream:
            try:
                r.proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-Bu",
                        str(Path(__file__).resolve()),
                        "_supervise",
                        job["attempt"],
                    ],
                    stdin=subprocess.PIPE,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, FSSCHED_RUNNING_PATH=str(r.path)),
                    pass_fds=tuple(lock.fileno() for lock in r.locks),
                    start_new_session=True,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                self.abort(r, f"launch error: {exc}")
                return
            r.phase = "gated"
            job.update(
                pid=r.proc.pid,
                log_path=str(log_path),
                started_ts=time.time(),
                started_at=now_bj(),
                status="running",
            )
        self.commit(r)

    def commit(self, r):
        info = proc_info(r.proc.pid)
        if info is None or info[0] == b"Z":
            self.abort(r, "supervisor exited before commit")
            return
        r.job["start_ticks"] = info[3]
        atomic_write_json(r.path, r.job)
        if (
            self.cancelled(r.jid)
            or sb.active("stop")
            or time.monotonic() >= r.deadline
            or any(sb.active(f"worker.{i}") for i in r.gpus)
        ):
            self.abort(r, "cancelled or unsafe at commit")
            return
        try:
            os.write(r.proc.stdin.fileno(), b"1")
        except BrokenPipeError:
            self.abort(r, "supervisor pipe closed")
            return
        r.phase = "running"
        r.proc.stdin.close()
        self.next_hb = 0

    def abort(self, r, reason):
        if r.proc and r.proc.stdin and not r.proc.stdin.closed:
            r.proc.stdin.close()
        finished(r.job, -1, reason)
        r.phase = "archive"

    def advance(self, r, now, sample, held):
        if r.phase == "verify":
            self.verify(r)
        if r.phase == "running":
            alive = r.proc.poll() is None if r.proc else identity_matches(r.job)
            if not alive:
                self.collect(r)
        elif r.phase != "archive":
            if now >= r.deadline:
                self.abort(r, f"{r.phase} timeout")
            elif self.cancelled(r.jid):
                self.abort(r, "cancelled before start")
            elif r.phase == "draining":
                victims = [self.jobs[j] for j in r.victims if j in self.jobs]
                if not victims:
                    try:
                        r.acquire(now)
                    except RuntimeError:
                        self.abort(r, "device reserved during checkpoint")
                else:
                    for victim in victims:
                        if victim.phase == "running":
                            self.request_checkpoint(r, victim)
                            if r.phase == "archive":
                                break
            elif sample is not None and sample[0] >= r.since:
                if set(r.gpus) & (held | set(self.pool.retiring)) or not sb.released(
                    sample[1], r.gpus
                ):
                    r.clear = 0
                else:
                    r.clear += 1
                if r.clear >= 2:
                    if r.phase == "gated":
                        self.commit(r)
                    else:
                        self.launch(r)
        if r.phase == "archive":
            self.archive(r)

    def withdraw(self, victim, challenger):
        path = preempt_file(self.dirs, victim.job["attempt"])
        try:
            if read_json(path).get("challenger") == challenger:
                os.replace(path, path.with_suffix(".withdrawn"))
        except FileNotFoundError:
            pass

    def request_checkpoint(self, r, victim):
        token = victim.job["attempt"]
        path = preempt_file(self.dirs, token)
        if exists(path):
            previous = read_json(path)
            if previous["challenger"] == r.jid and time.time() < previous["expires"]:
                return
            if time.time() < previous["expires"]:
                self.abort(r, "another checkpoint outstanding")
                return
        atomic_write_json(
            path,
            {
                "victim": token,
                "challenger": r.jid,
                "priority": r.job["priority"],
                "expires": time.time() + max(0, r.deadline - time.monotonic()),
            },
        )

    def claim(self, path, job, gpus, now, victims=()):
        jid = job["job_id"]
        dest = self.dirs["running"] / f"{self.node}.{path.name}"
        r = Ticket(job, dest, gpus)
        claimed = False
        try:
            if victims:
                r.phase = "draining"
                r.victims = tuple(v.jid for v in victims)
                r.deadline = now + PREEMPT_TIMEOUT
            else:
                r.acquire(now)
            if exists(dest):
                return False
            os.rename(path, dest)
            claimed = True
        except (FileNotFoundError, RuntimeError):
            return False
        except OSError:
            self.recovered = False
            raise
        finally:
            if not claimed:
                r.stack.close()
        self.jobs[jid] = r
        r.resume_phase = r.phase
        r.phase = "verify"
        self.verify(r)
        self.pool.stop(gpus)
        self.next_hb = 0
        return True

    def verify(self, r):
        try:
            current = read_json(r.path)
            validate(current, r.jid)
            if current.get("status") != "pending":
                raise ValueError("Expected a pending ticket after rename")
        except (ValueError, RecursionError) as exc:
            self.abort(r, f"Invalid ticket after rename: {exc}")
            return
        if current != r.job:
            r.job = current
            r.phase = "archive"
        else:
            r.phase = r.resume_phase

    def wait_for_challenger(self, job):
        jid = job.get("blocked_by")
        return bool(jid and any(self.dirs["running"].glob(f"*.{jid}.json")))

    def allocate(self, now, available):
        self.refresh_profile()
        ts = time.time()
        if self.handoff_timeout > 0 and now >= self.next_handoff_sweep:
            self.next_handoff_sweep = now + HEARTBEAT_INTERVAL
            sweep_offline_handoffs(self.dirs, self.node, ts, self.handoff_timeout)
        pending = []
        for path, job in list_pending_jobs(self.dirs["pending"], ts):
            jid = job["job_id"]
            try:
                if self.cancelled(jid):
                    cancel_pending(self.dirs, jid)
                    continue
                state, reason = dep_state(self.dirs, job)
                if state == "fail":
                    fail_pending_dep(self.dirs, jid, reason)
                    continue
                if state == "wait":
                    continue
                if ts < job.get("not_before_ts", 0):
                    continue
                if not self.wait_for_challenger(job):
                    self.ensure_probed_packages(job.get("require_pkgs"))
                    pending.append((path, job))
            except OSError as exc:
                log(f"Deferring {jid} due to transient I/O error: {exc}")
                continue
        peers = load_peer_statuses(self.dirs["status"], self.node, ts)
        self_meta = self.node_meta()
        gpu_count = len(self.devices) if self.devices else len(self.pool.gpus)
        previous = self.reserved_for
        self.reserved_for = reserve_node(self.dirs, self_meta, pending, available, peers, ts, gpu_count)
        if self.reserved_for != previous:
            self.next_hb = 0
        if self.reserved_for:
            pending = [item for item in pending if item[1]["job_id"] == self.reserved_for]
        for path, job in pending:
            jid = job["job_id"]
            if jid in self.jobs or not node_matches_job(self_meta, job):
                continue
            if should_defer_for_prefer_node(job, self.node, peers, ts):
                continue
            if should_defer_for_packing(job, available, gpu_count - len(available), peers, ts, gpu_count):
                continue
            gpus = choose_gpus(job, available)
            victims = ()
            if not gpus:
                if not job.get("preempt"):
                    continue
                if (
                    not job.get("node")
                    and not self.reserved_for
                    and any(
                        node_matches_job(p, job)
                        and not p.get("reserved_for")
                        and choose_gpus(job, p["available_gpus"])
                        for p in peers
                    )
                ):
                    continue
                draining = {j for r in self.jobs.values() for j in r.victims}
                candidates = [
                    r
                    for r in self.jobs.values()
                    if r.jid not in draining and not self.external.intersection(r.gpus)
                ]
                plan = preemption_plan(job, available, candidates)
                if not plan:
                    continue
                gpus, victims = plan
            if self.claim(path, job, gpus, now, victims):
                available.difference_update(gpus)

    def occupied(self):
        return self.blocked | {i for r in self.jobs.values() for i in r.gpus}

    def boostable_gpus(self):
        if self.no_standby:
            return set()
        out = set()
        for r in self.jobs.values():
            if r.phase == "running" and not r.job.get("no_util_boost", False):
                out.update(r.gpus)
        return out - self.external

    def heartbeat(self, now, busy, online=True):
        self.refresh_profile()
        fresh = self.devices and now - self.last_sample < 5 and self.recovered
        all_gpus = set(self.devices) if self.devices else set(self.pool.gpus)
        avail = sorted(all_gpus - busy) if online and fresh else []
        payload = {
            "cluster": CLUSTER_NAME,
            "node": self.node,
            "hostname": socket.gethostname(),
            "primary_ip": self.primary_ip,
            "boot": boot_id() if sys.platform == "linux" else "",
            "pid": os.getpid(),
            "online": online,
            "updated_at": now_bj(),
            "updated_ts": time.time(),
            "pool": self.pool_name,
            "image_group": self.image_group,
            "tags": list(self.tags),
            "env": self.node_env,
            "gpu_count": len(all_gpus),
            "available_gpus": avail,
            "busy_gpu_count": len(all_gpus) - len(avail),
            "standby_gpus": sorted(self.pool.workers),
            "boost_gpus": sorted(getattr(self.pool, "boosters", ())),
            "external_gpus": sorted(self.external),
            "reserved_for": self.reserved_for,
            "active_jobs": [
                dict(
                    job_id=r.jid,
                    phase=r.phase,
                    gpus=r.gpus,
                    **{k: r.job.get(k) for k in ("agent", "name", "pid", "started_at", "started_ts", "estimated_minutes", "log_path")},
                )
                for r in self.jobs.values()
            ],
        }
        if fresh:
            gpus_map = {}
            total_used = 0
            total_mib = 0
            utils = []
            for i, (u, t, p, ids) in self.devices.items():
                gpus_map[str(i)] = {
                    "used_mib": u,
                    "total_mib": t,
                    "util": p,
                    "pids": sorted(ids),
                }
                total_used += u
                total_mib += t
                utils.append(p)
            payload["gpus"] = gpus_map
            payload["gpu_summary"] = {
                "gpu_count": len(utils),
                "avg_util": round(sum(utils) / max(1, len(utils)), 1),
                "total_used_mib": total_used,
                "total_mib": total_mib,
            }
        atomic_write_json(self.dirs["status"] / f"node_{self.node}.json", payload)
        self.next_hb = now + HEARTBEAT_INTERVAL

    def tick(self, now, sample):
        reserved = set(sb.requested(self.pool.gpus))
        masks = managed_masks(self.jobs)
        held = self.pool.quick(now, reserved | self.occupied(), masks)
        if hasattr(self.pool, "stop_boost"):
            self.pool.stop_boost(set(self.pool.gpus) - self.boostable_gpus())
        if not self.recovered:
            self.recover()
        if sample is not None:
            if now - sample[0] > 4:
                sample = (sample[0], None)
            self.last_sample, self.devices = sample
            self.external = self.pool.observe(self.devices, reserved, masks)
        for r in list(self.jobs.values()):
            try:
                self.advance(r, now, sample, held)
            except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
                r.clear = 0
                log(f"Retry {r.jid} ({r.phase}): {exc}")
        if reserved - self.occupied():
            reserved = set(sb.requested(self.pool.gpus))
        busy = reserved | self.external | held | self.occupied()
        if sample is not None and self.devices:
            try:
                self.allocate(now, set(self.devices) - busy)
            except (OSError, ValueError, KeyError, RecursionError) as exc:
                log(f"Queue temporarily unavailable: {exc}")
            busy |= self.occupied()
            if not self.no_standby:
                self.pool.fill(now, self.devices, busy)
                if hasattr(self.pool, "manage_boost"):
                    self.pool.manage_boost(now, self.devices, self.boostable_gpus())
        elif sample is not None and hasattr(self.pool, "stop_boost"):
            self.pool.stop_boost(self.pool.gpus)
        if now >= self.next_hb:
            self.heartbeat(now, busy)

    def close(self):
        self.pool.close()
        for r in self.jobs.values():
            if r.phase == "gated":
                r.proc.stdin.close()
            r.stack.close()
        try:
            self.heartbeat(time.monotonic(), set(self.pool.gpus), online=False)
        except OSError as exc:
            log(f"Offline heartbeat failed: {exc}")


def check_duplicate_node_lease(dirs, node_id, primary_ip=None):
    """Refuse to start a daemon with a node ID currently active on another Pod.

    Checks boot_id and primary_ip in addition to hostname because containerized
    compute Pods frequently share an identical hostname.
    """
    status_path = dirs["status"] / f"node_{node_id}.json"
    try:
        peer = read_json(status_path)
    except (FileNotFoundError, ValueError, OSError, RecursionError):
        return
    if not peer.get("online"):
        return
    age = time.time() - peer.get("updated_ts", 0)
    if not (-5 <= age <= PEER_STALE_SECONDS):
        return
    cur_host = socket.gethostname()
    cur_boot = boot_id() if sys.platform == "linux" else ""
    cur_ip = primary_ip if primary_ip is not None else get_primary_ip()
    peer_boot = peer.get("boot") or ""
    peer_ip = peer.get("primary_ip") or ""
    if (
        peer.get("hostname") != cur_host
        or (cur_boot and peer_boot and peer_boot != cur_boot)
        or (cur_ip and peer_ip and peer_ip != cur_ip)
    ):
        raise RuntimeError(
            f"Node ID {node_id!r} is already active on host={peer.get('hostname')} "
            f"ip={peer_ip or 'unknown'} boot={peer_boot[:8]} pid={peer.get('pid')}; "
            "pick a unique --node ID"
        )


def run_daemon(
    node_id,
    queue_dir,
    quiet,
    mem_ratio,
    matmul_size,
    no_standby=False,
    config_path=None,
    cli_pool=None,
    cli_image_group=None,
    cli_tags=None,
    handoff_timeout=OFFLINE_HANDOFF_SECONDS,
    standby_mode=sb.DEFAULT_STANDBY_MODE,
    backend=None,
    util_boost=True,
    util_floor=sb.DEFAULT_UTIL_FLOOR,
    boost_quiet=sb.DEFAULT_BOOST_QUIET,
    boost_duty=sb.DEFAULT_BOOST_DUTY,
    boost_size=sb.DEFAULT_BOOST_MATMUL_SIZE,
):
    sb.check_config(quiet, mem_ratio, matmul_size, standby_mode)
    sb.check_boost_config(util_floor, boost_quiet, boost_duty, boost_size)
    valid_node(node_id)
    if handoff_timeout < 0:
        raise ValueError("handoff-timeout must be >= 0")
    if cli_pool:
        valid_label(cli_pool, "pool")
    if cli_image_group:
        valid_label(cli_image_group, "image-group")
    parsed_tags = parse_csv_items(cli_tags, validator=valid_label, field_name="tag") if cli_tags else []
    primary_ip = get_primary_ip()
    with sb.claim("watch"):
        while True:
            try:
                dirs = ensure_queue_dirs(queue_dir.absolute())
                break
            except (PermissionError, NotADirectoryError, FileExistsError):
                raise
            except OSError as exc:
                log(f"Queue initialization delayed: {exc}")
                if sb.active("stop"):
                    return
                time.sleep(1)
        check_duplicate_node_lease(dirs, node_id, primary_ip=primary_ip)
        pool = sb.WorkerPool(
            quiet,
            mem_ratio,
            matmul_size,
            mode=standby_mode,
            util_boost=(util_boost and not no_standby),
            util_floor=util_floor,
            boost_quiet=boost_quiet,
            boost_duty=boost_duty,
            boost_size=boost_size,
        )
        sampler = sb.Sampler(backend=backend)
        cfg_file = Path(config_path) if config_path else (dirs["root"] / "cluster_config.json")
        daemon = Scheduler(
            node_id,
            dirs,
            pool,
            no_standby,
            config_path=cfg_file,
            cli_pool=cli_pool,
            cli_image_group=cli_image_group,
            cli_tags=parsed_tags,
            primary_ip=primary_ip,
            handoff_timeout=handoff_timeout,
        )
        log(
            f"GPU Scheduler {node_id} started (ip={primary_ip or 'unknown'}, "
            f"pool={daemon.pool_name}, group={daemon.image_group}), queue={queue_dir}"
        )
        try:
            while not sb.active("stop"):
                now = time.monotonic()
                try:
                    daemon.tick(now, sampler.poll(now))
                except OSError as exc:
                    log(f"Retrying after I/O error: {exc}")
                time.sleep(sb.POLL_LOCK)
        finally:
            sampler.close()
            daemon.close()


def cancel_pending(dirs, jid):
    target = dirs["failed"] / (jid + ".json")
    if exists(target):
        return False
    try:
        os.rename(dirs["pending"] / target.name, target)
    except FileNotFoundError:
        return False
    job = read_json(target)
    finished(job, -15, "cancelled before start")
    atomic_write_json(target, job)
    return True


def find_job(dirs, jid):
    valid_id(jid)
    for folder_name in ("pending", "done", "failed"):
        path = dirs[folder_name] / f"{jid}.json"
        if exists(path):
            return folder_name, read_json(path)
    for path in dirs["running"].glob(f"*.{jid}.json"):
        if not path.name.startswith("."):
            return "running", read_json(path)
    legacy = dirs["running"] / f"{jid}.json"
    if exists(legacy):
        return "running", read_json(legacy)
    return None, None


def find_duplicates(dirs, dedup_key=None, name=None, agent=None, scope="active"):
    """Scan queue folders for matching existing jobs."""
    folders = ("pending", "running") if scope == "active" else ("pending", "running", "done")
    hits = []
    for state in folders:
        for path in dirs[state].glob("*.json"):
            if path.name.startswith("."):
                continue
            try:
                job = read_json(path)
            except (FileNotFoundError, OSError, ValueError, RecursionError):
                continue
            if dedup_key is not None and job.get("dedup_key") != dedup_key:
                continue
            if name is not None and job.get("name") != name:
                continue
            if agent is not None and job.get("agent") != agent:
                continue
            hits.append((state, job))
    hits.sort(key=lambda item: -item[1].get("created_ts", 0))
    return hits


def cmd_cancel(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    jid = valid_id(args.job_id)
    (dirs["cancel"] / jid).touch()
    if cancel_pending(dirs, jid):
        print(f"Cancelled pending job {jid}.")
    elif any(exists(dirs[state] / f"{jid}.json") for state in ("done", "failed")):
        print(f"Already finished: {jid}.")
    else:
        print(f"Cancellation requested for {jid}. Check ls for completion.")


def cmd_submit(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    pref_gpus = sb.cards(args.gpus) if args.gpus else None
    num_gpus = len(pref_gpus) if pref_gpus else args.num_gpus
    if not (1 <= num_gpus <= 16):
        raise ValueError("num_gpus must be between 1 and 16")
    if args.node:
        valid_node(args.node)
    if args.prefer_node:
        valid_node(args.prefer_node)

    pools = parse_csv_items(args.pool, validator=lambda v: valid_label(v, "pool"), field_name="pool")
    pool_val = None if not pools else (pools[0] if len(pools) == 1 else pools)
    groups = parse_csv_items(
        args.image_group,
        validator=lambda v: valid_label(v, "image-group"),
        field_name="image-group",
    )
    group_val = None if not groups else (groups[0] if len(groups) == 1 else groups)
    req_tags = parse_csv_items(
        args.require_tag, validator=lambda v: valid_label(v, "tag"), field_name="tag"
    )
    req_pkgs = parse_csv_items(args.require_pkg, validator=valid_pkg_spec, field_name="pkg")

    dedup_key = valid_dedup_key(args.dedup_key) if args.dedup_key else None
    if dedup_key:
        hits = find_duplicates(dirs, dedup_key=dedup_key, scope=args.dedup_scope)
        if hits:
            state, existing = hits[0]
            jid = existing.get("job_id")
            node = existing.get("assigned_node") or existing.get("node") or "auto"
            log_path = existing.get("log_path") or str(dirs["logs"] / f"{jid}.log")
            print(
                f"DEDUP_HIT existing_job_id={jid} status={state} "
                f"node={node} dedup_key={dedup_key} log={log_path}"
            )
            if args.dedup_return_existing:
                return 0
            return 2

    after_ok = parse_dep_ids(getattr(args, "after_ok", None))
    after_any = parse_dep_ids(getattr(args, "after_any", None))
    after_fail = parse_dep_ids(getattr(args, "after_fail", None))
    wf = getattr(args, "workflow_id", None) or None
    if wf is not None and not re.fullmatch(r"[\w-]{1,64}", wf):
        raise ValueError("Invalid --workflow-id")

    ts = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime(
        "%Y%m%d_%H%M%S"
    )
    slug = "".join(c if c.isalnum() else "_" for c in (args.name or "job"))[:24].strip("_") or "job"
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", args.agent):
        raise ValueError("Invalid agent")
    job_id = f"{ts}_{args.agent}_{slug}_{uuid.uuid4().hex}"

    env_map = {}
    for item in args.env or []:
        if "=" not in item:
            raise ValueError(f"Invalid --env {item!r}, expected KEY=VALUE")
        k, v = item.split("=", 1)
        env_map[k] = v

    job = {
        "cluster": CLUSTER_NAME,
        "job_id": job_id,
        "name": args.name or slug,
        "agent": args.agent,
        "num_gpus": num_gpus,
        "preferred_gpus": pref_gpus,
        "node": args.node,
        "prefer_node": args.prefer_node,
        "pool": pool_val,
        "image_group": group_val,
        "require_tags": req_tags,
        "require_pkgs": req_pkgs,
        "dedup_key": dedup_key,
        "cmd": args.cmd,
        "cwd": args.cwd or os.getcwd(),
        "preempt": args.preempt,
        "preemptible": args.preemptible,
        "no_util_boost": bool(getattr(args, "no_util_boost", False)),
        "after_ok": after_ok,
        "after_any": after_any,
        "after_fail": after_fail,
        "workflow_id": wf,
        "env": env_map,
        "priority": args.priority,
        "estimated_minutes": args.est_min,
        "timeout_minutes": args.timeout_min,
        "max_handoffs": args.max_handoffs,
        "max_retries": args.retries,
        "retry_delay_sec": args.retry_delay_sec,
        "notes": args.notes or "",
        "log_path": str(dirs["logs"] / f"{job_id}.log"),
        "created_at": now_bj(),
        "created_ts": time.time(),
        "status": "pending",
    }
    validate(job, job_id)
    deps = all_deps(job)
    if deps:
        missing = [d for d in deps if not dep_exists(dirs, d)]
        if missing:
            raise ValueError(f"Unknown upstream dependency job_id(s): {missing}")
        check_no_cycle(dirs, job_id, deps)

    # Non-blocking advisory check against currently online nodes
    online = load_peer_statuses(dirs["status"], None, time.time())
    if online and not any(node_matches_job(p, job) for p in online):
        print(
            "Warning: no currently online node matches placement constraints "
            f"(node={job['node']}, pool={pool_val}, image_group={group_val}, "
            f"tags={req_tags}, pkgs={req_pkgs}); job queued anyway.",
            file=sys.stderr,
        )

    (dirs["control"] / (job_id + ".id")).touch(exist_ok=False)
    atomic_write_json(dirs["pending"] / f"{job_id}.json", job, exclusive=True)
    print(f"Submitted job_id={job_id}")
    extras = []
    if pool_val:
        extras.append(f"pool={pool_val}")
    if group_val:
        extras.append(f"group={group_val}")
    if req_tags:
        extras.append(f"tags={req_tags}")
    if req_pkgs:
        extras.append(f"pkgs={req_pkgs}")
    if dedup_key:
        extras.append(f"dedup_key={dedup_key}")
    if wf:
        extras.append(f"wf={wf}")
    extra_str = (" | " + " | ".join(extras)) if extras else ""
    print(
        f"  name={job['name']} | agent={job['agent']} | gpus={pref_gpus or num_gpus} "
        f"| node={job['node'] or 'auto'} | priority={job['priority']}{extra_str}"
    )
    if deps:
        print(f"  deps: after_ok={after_ok} after_any={after_any} after_fail={after_fail}")
    print(f"  log={job['log_path']}")
    return 0


def cmd_check_dup(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    dkey = valid_dedup_key(args.dedup_key) if args.dedup_key else None
    if not any((dkey, args.name, args.agent)):
        raise ValueError("Provide at least one of --dedup-key, --name, or --agent")
    hits = find_duplicates(dirs, dedup_key=dkey, name=args.name, agent=args.agent, scope=args.scope)
    if args.json:
        payload = [
            {
                "state": st,
                "job_id": j.get("job_id"),
                "name": j.get("name"),
                "agent": j.get("agent"),
                "dedup_key": j.get("dedup_key"),
                "node": j.get("assigned_node") or j.get("node"),
                "gpus": j.get("assigned_gpus") or j.get("preferred_gpus") or j.get("num_gpus"),
                "created_at": j.get("created_at"),
                "log_path": j.get("log_path"),
            }
            for st, j in hits
        ]
        print(json.dumps({"matches": payload}, ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print("No matching jobs found.")
        return 0
    for st, j in hits:
        print(
            f"{st} {j.get('job_id')} agent={j.get('agent')} name={j.get('name')} "
            f"dedup_key={j.get('dedup_key')} node={j.get('assigned_node') or j.get('node') or 'auto'}"
        )
    return 0


def cmd_show(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    state, job = find_job(dirs, args.job_id)
    if job is None:
        raise FileNotFoundError(f"Job not found: {args.job_id}")
    info = dict(job)
    info["queue_state"] = state
    if state == "pending":
        try:
            ds, dr = dep_state(dirs, job)
        except OSError as exc:
            ds, dr = "unknown", str(exc)
        info["dep_state"] = ds
        info["dep_reason"] = dr
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print(f"job_id: {info['job_id']}")
    print(f"state: {state} (status={info.get('status')})")
    print(
        f"agent: {info.get('agent')} | name: {info.get('name')} | "
        f"priority: {info.get('priority')} | est: {info.get('estimated_minutes')}m"
    )
    print(
        f"placement: node={info.get('assigned_node') or info.get('node') or 'auto'} "
        f"pool={info.get('assigned_pool') or info.get('pool') or 'any'} "
        f"group={info.get('assigned_image_group') or info.get('image_group') or 'any'} "
        f"gpus={info.get('assigned_gpus') or info.get('preferred_gpus') or info.get('num_gpus')}"
    )
    if info.get("dedup_key"):
        print(f"dedup_key: {info['dedup_key']}")
    if info.get("workflow_id"):
        print(f"workflow_id: {info['workflow_id']}")
    if state == "pending" and info.get("dep_state") != "ready":
        print(f"deps: {info.get('dep_state')} ({info.get('dep_reason')})")
    if info.get("exit_code") is not None:
        print(f"result: rc={info.get('exit_code')} reason={info.get('finish_reason')}")
    print(f"log: {info.get('log_path') or (dirs['logs'] / (info['job_id'] + '.log'))}")
    return 0


def load_recent_results(dirs, limit=10, agent_filter=None, wf_filter=None):
    """Fast O(limit) recent-results loader using job_id timestamp filename ordering."""
    candidates = []
    for state in ("done", "failed"):
        try:
            for entry in os.scandir(dirs[state]):
                if entry.name.endswith(".json") and not entry.name.startswith("."):
                    candidates.append((entry.name, Path(entry.path)))
        except OSError:
            continue
    # job_id starts with YYYYMMDD_HHMMSS_..., so reverse-lex order closely tracks recency.
    candidates.sort(key=lambda item: item[0], reverse=True)
    scan_cap = max(limit * 4, 40) if not (agent_filter or wf_filter) else len(candidates)
    results = []
    for _name, path in candidates[:scan_cap]:
        try:
            job = read_json(path)
            if not number(job.get("finished_ts")):
                continue
            if agent_filter and job.get("agent") != agent_filter:
                continue
            if wf_filter and job.get("workflow_id") != wf_filter:
                continue
            results.append(job)
            if (agent_filter or wf_filter) and len(results) >= limit * 2:
                break
        except (FileNotFoundError, OSError, ValueError, RecursionError):
            continue
    return sorted(results, key=lambda j: -j["finished_ts"])[:limit]


def diagnose_waiting(job, dep_st, dep_reason, online_nodes, now_ts):
    """Explain why a pending job has not yet started."""
    if dep_st != "ready":
        return f"deps:{dep_st}({dep_reason})"
    nb = job.get("not_before_ts", 0)
    if now_ts < nb:
        return f"retry_backoff({int(nb - now_ts)}s)"
    if not online_nodes:
        return "no_online_nodes"
    pinned = job.get("node")
    online_map = {n["node"]: n for n in online_nodes}
    if pinned:
        peer = online_map.get(pinned)
        if not peer:
            return f"pinned_node_offline({pinned})"
        if not node_matches_job(peer, job):
            return f"pinned_node_incompatible({pinned})"
        if peer.get("reserved_for") and peer.get("reserved_for") != job["job_id"]:
            return f"pinned_node_reserved({pinned})"
        if not choose_gpus(job, peer.get("available_gpus", [])):
            return f"pinned_node_busy({pinned},avail={len(peer.get('available_gpus', []))},need={job['num_gpus']})"
        return "ready"
    compatible = [n for n in online_nodes if node_matches_job(n, job)]
    if not compatible:
        return "no_matching_node"
    unreserved = [
        n for n in compatible if not n.get("reserved_for") or n.get("reserved_for") == job["job_id"]
    ]
    if not unreserved:
        return "compatible_nodes_reserved"
    if any(choose_gpus(job, n.get("available_gpus", [])) for n in unreserved):
        return "ready"
    max_avail = max(len(n.get("available_gpus", [])) for n in unreserved)
    return f"waiting_gpus(need={job['num_gpus']},max_avail={max_avail})"


def cmd_prune_nodes(args):
    """Remove stale offline node status files that have no stranded running jobs."""
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    now_ts = time.time()
    pruned = []
    for path in sorted(dirs["status"].glob("node_*.json")):
        if path.name.startswith("."):
            continue
        node = path.stem[len("node_") :]
        if not is_valid_node(node):
            continue
        if any(dirs["running"].glob(f"{node}.*.json")):
            continue
        try:
            info = read_json(path)
            updated_ts = info.get("updated_ts", 0)
            age = now_ts - updated_ts if number(updated_ts) else float("inf")
            is_stale = (not info.get("online", True)) or age > PEER_STALE_SECONDS
        except (OSError, ValueError, RecursionError):
            age = float("inf")
            is_stale = True
        if is_stale and age >= args.older_than:
            if not args.dry_run:
                path.unlink(missing_ok=True)
            pruned.append((node, int(age) if math.isfinite(age) else -1))
    if not pruned:
        print("No stale node status files to prune.")
        return 0
    verb = "Would prune" if args.dry_run else "Pruned"
    for node, age in pruned:
        print(f"{verb} node_{node}.json (offline_age={age}s)")
    return 0



def _short_dep_id(dep_id):
    """Compact readable representation of a job_id for the DEPS column."""
    parts = dep_id.split("_")
    if len(parts) >= 5 and len(parts[-1]) == 32:
        slug = "_".join(parts[3:-1])[:16]
        return f"{slug}..{parts[-1][:6]}" if slug else f"{parts[1]}..{parts[-1][:6]}"
    return dep_id if len(dep_id) <= 22 else f"{dep_id[:14]}..{dep_id[-6:]}"


def format_deps_col(job, wide=False):
    """Format DAG dependencies and challenger blockers into a dedicated DEPS column."""
    items = []
    for prefix, key in (("ok", "after_ok"), ("any", "after_any"), ("fail", "after_fail")):
        for dep in job.get(key) or ():
            tag = dep if wide else _short_dep_id(dep)
            items.append(f"{prefix}:{tag}")
    if job.get("blocked_by"):
        dep = job["blocked_by"]
        items.append(f"blk:{dep if wide else _short_dep_id(dep)}")
    if not items:
        return "-"
    if not wide and len(items) > 2:
        return ",".join(items[:2]) + f",+{len(items) - 2}"
    return ",".join(items)


def format_table(headers, rows, indent="  "):
    """Render horizontally aligned columns with dynamic widths and no trailing spaces."""
    if not rows:
        return []
    ncols = len(headers)
    widths = [len(str(h)) for h in headers]
    str_rows = [[str(c) for c in r] for r in rows]
    for r in str_rows:
        for i in range(ncols):
            if len(r[i]) > widths[i]:
                widths[i] = len(r[i])

    def _fmt(vals):
        parts = [vals[i].ljust(widths[i]) for i in range(ncols - 1)]
        parts.append(vals[-1])
        return indent + "  ".join(parts)

    out = [_fmt([str(h) for h in headers])]
    out.append(_fmt(["-" * widths[i] for i in range(ncols - 1)] + ["-" * min(widths[-1], 24)]))
    for r in str_rows:
        out.append(_fmt(r))
    return out


def _bar(pct, width=10):
    filled = max(0, min(width, int(round(pct / 100.0 * width))))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _progress_bar(elapsed_sec, est_min, width=10):
    if elapsed_sec is None or not isinstance(est_min, (int, float)) or est_min <= 0:
        return "[" + "-" * width + "]  --%"
    pct = (elapsed_sec / (est_min * 60.0)) * 100.0
    if pct > 100.0:
        return "[" + "!" * width + f"] {min(pct, 9999):4.0f}%"
    return f"{_bar(pct, width)} {pct:4.0f}%"


def _load_running_meta(dirs, online):
    meta = {}
    rdir = dirs["running"]
    if not rdir.is_dir():
        return meta
    for n in online:
        node = str(n.get("node") or "")
        for entry in n.get("active_jobs") or ():
            jid = str(entry.get("job_id") or "")
            if not jid:
                continue
            for p in ([rdir / f"{node}.{jid}.json"] if node else []) + [rdir / f"{jid}.json"]:
                try:
                    t = read_json(p)
                except (OSError, ValueError):
                    continue
                meta[jid] = {
                    "estimated_minutes": t.get("estimated_minutes"),
                    "started_ts": t.get("started_ts"),
                }
                break
    return meta


def render_top(dirs, pool_filter=None):
    now_ts = time.time()
    online = load_peer_statuses(dirs["status"], None, now_ts)
    if pool_filter:
        online = [n for n in online if n.get("pool") == pool_filter]
    pending = list_pending_jobs(dirs["pending"], now_ts, readonly=True)
    run_meta = _load_running_meta(dirs, online)
    lines = [
        f"=== PodQueue Top ({CLUSTER_NAME}) | {now_bj()} | "
        f"Online Nodes: {len(online)} | Pending: {len(pending)} ==="
    ]
    if not online:
        lines.append("  (no online nodes)")
    for n in sorted(online, key=lambda x: x["node"]):
        gmap = n.get("gpus") or {}
        gpu_cnt = n.get("gpu_count") or len(gmap) or 8
        avail = len(n.get("available_gpus") or ())
        stby = len(n.get("standby_gpus") or ())
        boost = n.get("boost_gpus") or []
        running_jobs = n.get("active_jobs") or []
        summary = n.get("gpu_summary") or {}
        avg_u = summary.get("avg_util", 0.0)
        tot_u = summary.get("total_used_mib", 0)
        tot_m = summary.get("total_mib", 1)
        mem_pct = 100.0 * tot_u / max(1, tot_m)
        boost_str = f" boost={boost}" if boost else ""
        lines.append(
            f"Node {n['node']:<6} pool={str(n.get('pool', '-')):<8} "
            f"avail={avail}/{gpu_cnt} stby={stby}{boost_str} jobs={len(running_jobs)} "
            f"util={_bar(avg_u)} {avg_u:5.1f}% mem={_bar(mem_pct)} {mem_pct:5.1f}%"
        )
        for entry in running_jobs[:4]:
            jid = str(entry.get("job_id") or "")
            rm = run_meta.get(jid, {})
            est = entry.get("estimated_minutes")
            if est is None:
                est = rm.get("estimated_minutes")
            st_ts = entry.get("started_ts")
            if st_ts is None:
                st_ts = rm.get("started_ts")
            elapsed = max(0, int(now_ts - st_ts)) if isinstance(st_ts, (int, float)) else None
            if elapsed is None and entry.get("started_at"):
                try:
                    elapsed = max(
                        0,
                        int(now_ts - datetime.datetime.fromisoformat(entry["started_at"]).timestamp()),
                    )
                except (ValueError, TypeError):
                    elapsed = None
            age = (
                f"{elapsed // 3600:02}:{elapsed // 60 % 60:02}:{elapsed % 60:02}"
                if elapsed is not None
                else "--:--:--"
            )
            est_lbl = f"{int(round(est))}m" if isinstance(est, (int, float)) and est > 0 else "?m"
            prog = _progress_bar(elapsed, est)
            btag = " +B" if set(entry.get("gpus") or ()).intersection(boost) else ""
            lines.append(
                f"    -> [{entry.get('phase')}] {age}/{est_lbl} {prog} "
                f"{entry.get('job_id')} agent={entry.get('agent')} gpus={entry.get('gpus')}{btag}"
            )
    if pending:
        lines.append(f"Pending Queue ({len(pending)}):")
        rows = []
        for _, job in pending[:15]:
            ds, dr = dep_state(dirs, job)
            why = diagnose_waiting(job, ds, dr, online, now_ts)
            rows.append([
                str(job["priority"]),
                job.get("agent") or "-",
                str(job["num_gpus"]),
                job.get("node") or (f"~{job['prefer_node']}" if job.get("prefer_node") else "auto"),
                str(job.get("pool") or "any"),
                f"{job.get('estimated_minutes', 30)}m",
                ds,
                format_deps_col(job),
                why,
                job["job_id"],
            ])
        lines.extend(
            format_table(
                ["PRI", "AGENT", "GPUS", "NODE", "POOL", "EST", "DEP_ST", "DEPS", "WHY", "JOB_ID"],
                rows,
            )
        )
    return "\n".join(lines)


def cmd_top(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    while True:
        frame = render_top(dirs, pool_filter=args.pool)
        if not args.once:
            sys.stdout.write("\033[2J\033[H")
        print(frame, flush=True)
        if args.once:
            return 0
        time.sleep(max(0.5, args.interval))


def cmd_ls(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    now_ts = time.time()
    online = load_peer_statuses(dirs["status"], None, now_ts)
    online_map = {p["node"]: p for p in online}
    known_nodes = sorted(
        {
            p.stem[len("node_") :]
            for p in dirs["status"].glob("node_*.json")
            if not p.name.startswith(".") and is_valid_node(p.stem[len("node_") :])
        }
        | set(online_map)
    )

    pool_filter = args.pool
    agent_filter = args.agent
    wf_filter = args.workflow_id

    pending_rows = []
    for _, job in list_pending_jobs(dirs["pending"], now_ts, readonly=True):
        if agent_filter and job.get("agent") != agent_filter:
            continue
        if wf_filter and job.get("workflow_id") != wf_filter:
            continue
        if pool_filter:
            jp = job.get("pool")
            jp_list = [jp] if isinstance(jp, str) else (jp or [])
            if pool_filter not in jp_list:
                continue
        try:
            state, reason = dep_state(dirs, job)
        except OSError as exc:
            state, reason = "unknown", str(exc)
        pending_rows.append((job, state, reason))

    recent = load_recent_results(
        dirs, limit=args.limit, agent_filter=agent_filter, wf_filter=wf_filter
    )

    if args.json:
        nodes_out = []
        for node in known_nodes:
            peer = online_map.get(node)
            if not peer:
                if getattr(args, "all", False) and not pool_filter:
                    nodes_out.append({"node": node, "online": False})
                continue
            if pool_filter and peer.get("pool") != pool_filter:
                continue
            nodes_out.append(peer)
        payload = {
            "cluster": CLUSTER_NAME,
            "generated_at": now_bj(),
            "nodes": nodes_out,
            "pending": [
                dict(
                    j,
                    dep_state=ds,
                    dep_reason=dr,
                    why_waiting=diagnose_waiting(j, ds, dr, online, now_ts),
                )
                for j, ds, dr in pending_rows
            ],
            "recent_results": recent,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    show_all = bool(getattr(args, "all", False))
    visible_nodes = [
        node for node in known_nodes
        if (node in online_map and (not pool_filter or online_map[node].get("pool") == pool_filter))
        or (show_all and node not in online_map and not pool_filter)
    ]
    if not visible_nodes:
        print("Nodes: (none online)")
    for node in visible_nodes:
        peer = online_map.get(node)
        if not peer:
            print(f"Node {node}: offline or stale")
            continue
        if pool_filter and peer.get("pool") != pool_filter:
            continue
        summary = peer.get("gpu_summary") or {}
        util_str = (
            f" util={summary['avg_util']}% mem={summary['total_used_mib']}/{summary['total_mib']}MiB"
            if summary
            else ""
        )
        boost_gpus = peer.get("boost_gpus") or []
        boost_str = f" boost={boost_gpus}" if boost_gpus else ""
        print(
            f"Node {node} [pool={peer.get('pool', '?')} group={peer.get('image_group', '?')} "
            f"ip={peer.get('primary_ip') or '?'}]: available={peer['available_gpus']} "
            f"standby={peer.get('standby_gpus')}{boost_str} reserved_for={peer.get('reserved_for')}{util_str}"
        )
        for entry in peer.get("active_jobs", []):
            print(
                f"  {entry.get('phase')} {entry.get('job_id')} "
                f"agent={entry.get('agent')} GPUs={entry.get('gpus')}"
            )
    wide = bool(getattr(args, "wide", False))
    print(f"Pending ({len(pending_rows)}):")
    if pending_rows:
        p_rows = []
        for job, state, reason in pending_rows:
            why = diagnose_waiting(job, state, reason, online, now_ts)
            node_col = job.get("node") or (
                f"~{job['prefer_node']}" if job.get("prefer_node") else "auto"
            )
            pool_val = job.get("pool")
            pool_col = ",".join(pool_val) if isinstance(pool_val, list) else (pool_val or "any")
            p_rows.append([
                str(job["priority"]),
                job.get("agent") or "-",
                str(job["num_gpus"]),
                node_col,
                pool_col,
                f"{job.get('estimated_minutes', 30)}m",
                "R" if job.get("resume") else "-",
                state,
                format_deps_col(job, wide=wide),
                why,
                job["job_id"],
            ])
        for line in format_table(
            ["PRI", "AGENT", "GPUS", "NODE", "POOL", "EST", "RES", "DEP_ST", "DEPS", "WHY", "JOB_ID"],
            p_rows,
        ):
            print(line)
    print(f"Recent results ({len(recent)}):")
    if recent:
        r_rows = [
            [
                str(job.get("status") or "-"),
                str(job.get("exit_code")),
                str(job.get("agent") or "-"),
                str(job.get("finish_reason") or "-"),
                str(job.get("job_id") or "-"),
            ]
            for job in recent
        ]
        for line in format_table(["STATUS", "RC", "AGENT", "REASON", "JOB_ID"], r_rows):
            print(line)
    return 0


def cmd_set_node(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    node = valid_node(args.node)
    cfg_path = Path(args.config) if args.config else (dirs["root"] / "cluster_config.json")
    cfg, _ = load_cluster_config(cfg_path)
    nodes = cfg.setdefault("nodes", {})
    entry = dict(nodes.get(node) or {})
    if args.pool is not None:
        entry["pool"] = valid_label(args.pool, "pool")
    if args.image_group is not None:
        entry["image_group"] = valid_label(args.image_group, "image-group")
    if args.clear_tags:
        entry["tags"] = []
    elif args.tags:
        entry["tags"] = parse_csv_items(
            args.tags, validator=lambda v: valid_label(v, "tag"), field_name="tag"
        )
    if args.notes is not None:
        entry["notes"] = args.notes
    nodes[node] = entry
    cfg["updated_at"] = now_bj()
    atomic_write_json(cfg_path, cfg)
    print(f"Updated {node} in {cfg_path}:")
    print(json.dumps(entry, ensure_ascii=False, indent=2))
    return 0


def cmd_config(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    cfg_path = Path(args.config) if args.config else (dirs["root"] / "cluster_config.json")
    cfg, loaded_from = load_cluster_config(cfg_path)
    if args.json:
        print(json.dumps({"config_path": str(loaded_from), "config": cfg}, ensure_ascii=False, indent=2))
        return 0
    print(f"Config source: {loaded_from}")
    if cfg.get("notes"):
        print(f"Notes: {cfg['notes']}")
    for node, entry in sorted((cfg.get("nodes") or {}).items()):
        print(
            f"  {node}: pool={entry.get('pool')} group={entry.get('image_group')} "
            f"tags={entry.get('tags', [])} expected_ip={entry.get('expected_ip', '')}"
        )
    return 0


def cmd_handoff(args):
    """Manually hand off stranded running jobs from an offline node or a specific job_id."""
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    now_ts = time.time()
    target = args.target
    matched_paths = []
    if is_valid_node(target) and list(dirs["running"].glob(f"{target}.*.json")):
        age = node_offline_age(dirs, target, now_ts)
        if age is None and not args.force:
            raise RuntimeError(
                f"Node {target} is still online; pass --force only if you are sure it is dead"
            )
        matched_paths = sorted(
            p for p in dirs["running"].glob(f"{target}.*.json") if not p.name.startswith(".")
        )
    else:
        jid = valid_id(target)
        for p in sorted(dirs["running"].glob(f"*.{jid}.json")):
            if p.name.startswith("."):
                continue
            dead_node = p.stem.partition(".")[0]
            age = node_offline_age(dirs, dead_node, now_ts)
            if age is None and not args.force:
                raise RuntimeError(
                    f"Job {jid} is on online node {dead_node}; pass --force only if it is dead"
                )
            matched_paths.append(p)
    if not matched_paths:
        print(f"No stranded running jobs matched {target!r}.")
        return 0
    for path in matched_paths:
        dead_node = path.stem.partition(".")[0]
        outcome, jid = handoff_running_ticket(
            dirs,
            path,
            dead_node,
            reason=f"manual handoff from {dead_node}",
            clear_node=args.clear_node,
        )
        print(f"{jid}: {outcome} (from {dead_node}, clear_node={args.clear_node})")
    return 0


def _find_non_pending_state(dirs, jid):
    for p in sorted(dirs["running"].glob(f"*.{jid}.json")):
        if p.name.startswith("."):
            continue
        try:
            job = read_json(p)
            node = job.get("assigned_node") or p.stem.partition(".")[0]
            prio = job.get("priority")
            return f"already running on {node} (priority={prio}); only pending jobs can be reprioritized in place"
        except (OSError, ValueError):
            return f"already running ({p.name}); only pending jobs can be reprioritized in place"
    if exists(dirs["running"] / f"{jid}.json"):
        return "already running; only pending jobs can be reprioritized in place"
    if exists(dirs["done"] / f"{jid}.json"):
        return "already done"
    if exists(dirs["failed"] / f"{jid}.json"):
        return "already failed"
    return "job not found"


def reprioritize_pending_job(dirs, job_id, new_priority):
    """Atomically update a pending job's priority without risking resurrection of claimed jobs."""
    jid = valid_id(job_id)
    if type(new_priority) is not int:
        raise ValueError("Priority must be an integer")
    src = dirs["pending"] / f"{jid}.json"
    staged = dirs["pending"] / f".repri.{jid}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        os.rename(src, staged)
    except FileNotFoundError:
        return {
            "job_id": jid,
            "ok": False,
            "reason": _find_non_pending_state(dirs, jid),
        }
    try:
        job = read_json(staged)
        if job.get("status") != "pending":
            raise ValueError(f"Job {jid} status is {job.get('status')!r}, expected 'pending'")
        old_priority = job.get("priority")
        job["priority"] = new_priority
        job["priority_updated_at"] = now_bj()
        atomic_write_json(src, job, exclusive=True)
    except BaseException:
        if not exists(src) and exists(staged):
            try:
                os.rename(staged, src)
            except OSError:
                pass
        raise
    else:
        staged.unlink(missing_ok=True)
    return {
        "job_id": jid,
        "ok": True,
        "name": job.get("name"),
        "agent": job.get("agent"),
        "old_priority": old_priority,
        "priority": new_priority,
        "updated_at": job["priority_updated_at"],
    }


def _parse_set_priority_args(args):
    targets = list(args.targets or [])
    new_priority = args.priority
    if new_priority is None:
        if args.workflow_id:
            if len(targets) == 1:
                raw_prio = targets.pop()
                try:
                    new_priority = int(raw_prio)
                except ValueError as exc:
                    raise ValueError(f"Invalid priority {raw_prio!r}; pass --priority <INT>") from exc
            else:
                raise ValueError("Pass --priority <INT> (or -p <INT>) when using --workflow-id")
        else:
            if len(targets) < 2:
                raise ValueError("Usage: set-priority <job_id> <priority> or set-priority <job_id...> -p <priority>")
            raw_prio = targets.pop()
            try:
                new_priority = int(raw_prio)
            except ValueError as exc:
                raise ValueError(f"Invalid priority {raw_prio!r}; must be an integer") from exc
    return targets, new_priority


def cmd_set_priority(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    explicit_ids, new_priority = _parse_set_priority_args(args)
    job_ids = []
    seen = set()
    for raw_id in explicit_ids:
        jid = valid_id(raw_id)
        if jid not in seen:
            seen.add(jid)
            job_ids.append(jid)
    if args.workflow_id:
        for _, job in list_pending_jobs(dirs["pending"], readonly=True):
            if job.get("workflow_id") == args.workflow_id:
                jid = job["job_id"]
                if jid not in seen:
                    seen.add(jid)
                    job_ids.append(jid)
    if not job_ids:
        if args.json:
            print(json.dumps({"updated": [], "failed": [], "priority": new_priority}, ensure_ascii=False, indent=2))
        else:
            print("No matching pending jobs found.")
        return 1
    updated, failed = [], []
    for jid in job_ids:
        res = reprioritize_pending_job(dirs, jid, new_priority)
        if res["ok"]:
            updated.append(res)
        else:
            failed.append(res)
    if args.json:
        print(
            json.dumps(
                {"priority": new_priority, "updated": updated, "failed": failed},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for res in updated:
            print(f"Updated {res['job_id']}: priority {res['old_priority']} -> {res['priority']}")
        for res in failed:
            print(f"Skipped {res['job_id']}: {res['reason']}", file=sys.stderr)
    return 0 if not failed else 1


def cmd_logs(args):
    dirs = ensure_queue_dirs(Path(args.queue_dir))
    log_path = dirs["logs"] / f"{valid_id(args.job_id)}.log"
    if not log_path.exists():
        raise FileNotFoundError(f"Log not found: {log_path}")
    with log_path.open(encoding="utf-8", errors="replace") as stream:
        for line in deque(stream, maxlen=args.lines):
            print(line.rstrip("\n"))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-dir", default=DEFAULT_QUEUE_DIR)
    subs = parser.add_subparsers(dest="subcmd", required=True)

    d = subs.add_parser("daemon", help="Run scheduler + standby daemon on an 8-GPU node")
    d.add_argument("--node", required=True, help="Unique node ID, e.g. N01, N02, N03, N04, ...")
    d.add_argument("--pool", default=None, help="Fallback pool name if node not in cluster_config.json")
    d.add_argument("--image-group", default=None, help="Fallback image group if node not in cluster_config.json")
    d.add_argument("--tag", action="append", default=[], help="Fallback node tag(s), comma-separated or repeatable")
    d.add_argument("--config", default=None, help="Optional path to cluster_config.json")
    d.add_argument("--quiet", type=int, default=sb.DEFAULT_QUIET)
    d.add_argument("--mem-ratio", type=float, default=sb.DEFAULT_MEM_RATIO)
    d.add_argument("--matmul-size", type=int, default=sb.DEFAULT_MATMUL_SIZE)
    d.add_argument("--no-standby", action="store_true")
    d.add_argument("--standby-mode", choices=("steady", "wave"), default=sb.DEFAULT_STANDBY_MODE)
    d.add_argument(
        "--no-util-boost",
        action="store_true",
        help="Disable co-located compute padding for low-utilization (<50%%) managed jobs",
    )
    d.add_argument("--util-floor", type=int, default=sb.DEFAULT_UTIL_FLOOR, help="Trigger boost below this util%% (default 50)")
    d.add_argument("--boost-quiet", type=int, default=sb.DEFAULT_BOOST_QUIET, help="Seconds below util-floor before boosting (default 120)")
    d.add_argument("--boost-duty", type=float, default=sb.DEFAULT_BOOST_DUTY, help="Boost compute duty cycle 0.10..0.90 (default 0.65)")
    d.add_argument("--boost-matmul-size", type=int, default=sb.DEFAULT_BOOST_MATMUL_SIZE, help="Boost BF16 matmul size (default 2048)")
    d.add_argument("--backend", choices=("auto", "nvidia", "xpu"), default=sb.BACKEND)
    d.add_argument(
        "--handoff-timeout",
        type=float,
        default=OFFLINE_HANDOFF_SECONDS,
        help="Seconds a peer must be offline before handing off its running jobs (0=disable)",
    )

    s = subs.add_parser("submit", help="Submit a GPU job to the shared filesystem queue")
    s.add_argument("--name", required=True)
    s.add_argument("--agent", default="manual")
    s.add_argument("--num-gpus", type=int, default=1)
    s.add_argument("--gpus", default=None, help="Specific physical GPU IDs, e.g. 0 or 1-7")
    s.add_argument("--node", default=None, help="Optional hard-pinned node ID, e.g. N01..N04")
    s.add_argument("--prefer-node", default=None, help="Optional soft-affinity node ID")
    s.add_argument("--pool", action="append", default=[], help="Target pool(s), e.g. pool_a or pool_b or pool_a,pool_b")
    s.add_argument("--image-group", action="append", default=[], help="Target image group(s), e.g. tf51_diff027")
    s.add_argument("--require-tag", action="append", default=[], help="Required node tag(s), repeatable/comma-separated")
    s.add_argument(
        "--require-pkg",
        action="append",
        default=[],
        help="Package constraint(s), e.g. diffusers, !diffusers, transformers>=5.0, transformers<5.0",
    )
    s.add_argument("--dedup-key", default=None, help="Optional deduplication key")
    s.add_argument("--dedup-scope", choices=("active", "all"), default="active")
    s.add_argument(
        "--dedup-return-existing",
        action="store_true",
        help="Exit 0 instead of 2 when --dedup-key hits an existing job",
    )
    s.add_argument("--cmd", required=True, help="Shell command to execute")
    s.add_argument("--cwd", default=None)
    s.add_argument("--env", action="append", default=[])
    s.add_argument("--priority", type=int, default=DEFAULT_PRIORITY)
    s.add_argument("--est-min", type=int, default=30)
    s.add_argument("--timeout-min", type=int, default=0)
    s.add_argument(
        "--max-handoffs",
        type=int,
        default=DEFAULT_MAX_HANDOFFS,
        help="Max automatic requeues if the running node goes offline (0=disable)",
    )
    s.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="Optional automatic retries on non-zero exit with exponential backoff (default 0)",
    )
    s.add_argument(
        "--retry-delay-sec",
        type=int,
        default=DEFAULT_RETRY_DELAY_SECONDS,
        help="Base delay in seconds before retrying a failed job (default 10)",
    )
    s.add_argument("--notes", default="")
    s.add_argument("--after-ok", action="append", default=[], help="Comma-separated job IDs that must succeed first")
    s.add_argument("--after-any", action="append", default=[], help="Comma-separated job IDs that must finish first")
    s.add_argument("--after-fail", action="append", default=[], help="Comma-separated job IDs that must fail first")
    s.add_argument("--workflow-id", default=None, help="Optional workflow group ID")
    s.add_argument(
        "--preemptible",
        action="store_true",
        help="Command polls FSSCHED_PREEMPT_FILE, checkpoints, exits 75 and supports FSSCHED_RESUME=1",
    )
    s.add_argument(
        "--preempt", action="store_true", help="Request checkpoints from lower-priority opt-in jobs"
    )
    s.add_argument(
        "--no-util-boost",
        action="store_true",
        help="Opt out of co-located compute padding when GPU utilization stays below 50%%",
    )

    ls_p = subs.add_parser("ls", help="Show nodes, running jobs, pending queue, and recent history")
    ls_p.add_argument("--json", action="store_true")
    ls_p.add_argument("--pool", default=None)
    ls_p.add_argument("--agent", default=None)
    ls_p.add_argument("--workflow-id", default=None)
    ls_p.add_argument("--limit", type=int, default=10)
    ls_p.add_argument("--wide", action="store_true", help="Show full upstream dependency job IDs")
    ls_p.add_argument("--all", action="store_true", help="Also display offline/stale historical nodes")

    sh = subs.add_parser("show", aliases=["status"], help="Show detailed status for one job_id")
    sh.add_argument("job_id")
    sh.add_argument("--json", action="store_true")

    cd = subs.add_parser("check-dup", help="Check whether a matching job already exists")
    cd.add_argument("--dedup-key", default=None)
    cd.add_argument("--name", default=None)
    cd.add_argument("--agent", default=None)
    cd.add_argument("--scope", choices=("active", "all"), default="active")
    cd.add_argument("--json", action="store_true")

    sn = subs.add_parser("set-node", help="Update node pool/image-group/tags in cluster_config.json")
    sn.add_argument("node")
    sn.add_argument("--pool", default=None)
    sn.add_argument("--image-group", default=None)
    sn.add_argument("--tags", action="append", default=[])
    sn.add_argument("--clear-tags", action="store_true")
    sn.add_argument("--notes", default=None)
    sn.add_argument("--config", default=None)

    cf = subs.add_parser("config", help="Show current cluster_config.json")
    cf.add_argument("--config", default=None)
    cf.add_argument("--json", action="store_true")

    c = subs.add_parser("cancel", help="Cancel a pending or running job")
    c.add_argument("job_id")

    sp = subs.add_parser(
        "set-priority",
        aliases=["reprioritize"],
        help="Change priority of pending job(s) in place",
    )
    sp.add_argument(
        "targets",
        nargs="*",
        help="Pending job_id(s), optionally followed by integer priority when -p/--priority is omitted",
    )
    sp.add_argument("-p", "--priority", type=int, default=None, help="New integer priority (higher runs sooner)")
    sp.add_argument("--workflow-id", default=None, help="Update all pending jobs in this workflow_id")
    sp.add_argument("--json", action="store_true", help="Print machine-readable JSON result")

    ho = subs.add_parser("handoff", help="Hand off stranded running jobs from an offline node or job_id")
    ho.add_argument("target", help="Offline node ID (e.g. N04) or running job_id")
    ho.add_argument("--clear-node", action="store_true", help="Clear pinned --node constraint when requeuing")
    ho.add_argument("--force", action="store_true", help="Bypass online-node safety check")

    lg = subs.add_parser("logs", help="Show tail of a job log")
    lg.add_argument("job_id")
    lg.add_argument("-n", "--lines", type=int, default=50)

    pn = subs.add_parser("prune-nodes", help="Remove stale offline node status files")
    pn.add_argument("--older-than", type=int, default=3600, help="Min offline age in seconds (default 3600)")
    pn.add_argument("--dry-run", action="store_true")

    tp = subs.add_parser("top", help="Live terminal dashboard of cluster nodes and queue")
    tp.add_argument("--interval", type=float, default=2.0)
    tp.add_argument("--pool", default=None)
    tp.add_argument("--once", action="store_true")

    subs.add_parser("stop", help="Stop local GPU scheduler daemon (keeps running jobs untouched)")

    args = parser.parse_args(argv)
    if args.subcmd == "daemon":
        run_daemon(
            node_id=args.node,
            queue_dir=Path(args.queue_dir),
            quiet=args.quiet,
            mem_ratio=args.mem_ratio,
            matmul_size=args.matmul_size,
            no_standby=args.no_standby,
            config_path=args.config,
            cli_pool=args.pool,
            cli_image_group=args.image_group,
            cli_tags=args.tag,
            handoff_timeout=args.handoff_timeout,
            standby_mode=args.standby_mode,
            backend=args.backend,
            util_boost=not args.no_util_boost,
            util_floor=args.util_floor,
            boost_quiet=args.boost_quiet,
            boost_duty=args.boost_duty,
            boost_size=args.boost_matmul_size,
        )
        return 0
    if args.subcmd == "submit":
        return cmd_submit(args)
    if args.subcmd == "ls":
        return cmd_ls(args)
    if args.subcmd in ("show", "status"):
        return cmd_show(args)
    if args.subcmd == "check-dup":
        return cmd_check_dup(args)
    if args.subcmd == "set-node":
        return cmd_set_node(args)
    if args.subcmd == "config":
        return cmd_config(args)
    if args.subcmd == "cancel":
        cmd_cancel(args)
        return 0
    if args.subcmd in ("set-priority", "reprioritize"):
        return cmd_set_priority(args)
    if args.subcmd == "handoff":
        return cmd_handoff(args)
    if args.subcmd == "prune-nodes":
        return cmd_prune_nodes(args)
    if args.subcmd == "top":
        return cmd_top(args)
    if args.subcmd == "logs":
        return cmd_logs(args)
    if args.subcmd == "stop":
        with sb.claim("stop"):
            for _ in range(100):
                if not sb.active("watch") and not sb.active_workers() and not sb.active_boosters():
                    log("Scheduler & standby stopped.")
                    return 0
                time.sleep(0.25)
            raise RuntimeError("Timed out waiting for scheduler to stop.")
    return 0


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "_supervise":
            supervise(sys.argv[2])
        else:
            sys.exit(main() or 0)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Stopped: {exc}")
