"""Multi-node GPU worker lifecycle and cooperative per-device reservations.

Supports both NVIDIA (`nvidia-smi`) and Kunlunxin XPU (`xpu-smi`) backends with
dynamic device counts (1..N GPUs), steady or realistic wave-profile standby
loads, kernel-scoped abstract UNIX socket locks, and Linux /proc descendant-tree
filtering. Python 3.8+ compatible.
"""

import argparse
import errno
import os
import random
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

DEFAULT_GPUS = tuple(range(8))
GPUS = DEFAULT_GPUS
PREFIX = os.environ.get("FSSCHED_SOCKET_PREFIX", "\0fssched.gpu.v1.")
BACKEND = os.environ.get("FSSCHED_BACKEND", "auto").lower()
POLL_LOCK = 0.10
POLL_SMI = 0.5
MAX_IDLE_MIB = 128
DEFAULT_MINUTES = 0
DEFAULT_MEM_RATIO = 0.80
DEFAULT_MATMUL_SIZE = 4096
DEFAULT_QUIET = 30
DEFAULT_STANDBY_MODE = "steady"
DEFAULT_UTIL_FLOOR = 50
DEFAULT_BOOST_QUIET = 120
DEFAULT_BOOST_DUTY = 0.65
DEFAULT_BOOST_MATMUL_SIZE = 2048
BOOST_START_MEM_RATIO = 0.85
BOOST_STOP_MEM_RATIO = 0.88
BOOST_START_FREE_MIB = 12288
BOOST_STOP_FREE_MIB = 8192
BOOST_HIGH_UTIL = 92
BOOST_HIGH_HOLD = 15
HEALTHY_SECONDS = 60
MAX_ALLOCATIONS = 256
MAX_BACKOFF = 300
SMI_YIELD_FAILS = 3

SCHEDULER_SCRIPTS = (
    "gpu_standby.py",
    "gpu_scheduler.py",
)

_RESOLVED_BACKEND = None


def log(s):
    print(time.strftime("%T"), s, flush=True)


def resolve_backend(backend=None):
    """Detect active accelerator SMI backend: 'nvidia' or 'xpu'."""
    global _RESOLVED_BACKEND
    choice = (backend or BACKEND or "auto").lower()
    if choice in ("nvidia", "xpu"):
        return choice
    if choice != "auto":
        raise ValueError(f"Unsupported backend: {choice!r} (use auto, nvidia, or xpu)")
    if _RESOLVED_BACKEND is None:
        if shutil.which("nvidia-smi"):
            _RESOLVED_BACKEND = "nvidia"
        elif shutil.which("xpu-smi"):
            _RESOLVED_BACKEND = "xpu"
        else:
            raise RuntimeError("Neither nvidia-smi nor xpu-smi found in PATH")
    return _RESOLVED_BACKEND


def parse_xpu(text):
    """Parse xpu-smi output for any N >= 1 cards; reject truncated snapshots."""
    header, found, table = text.partition("Processes:")
    if not found:
        raise ValueError("Missing process table")
    devices = {}
    idx = None
    for line in header.splitlines():
        card = re.search(r"^\|\s*(\d+)\s+\S+", line)
        if card and "XPU" not in line and "Fan" not in line:
            # Matches rows like "|   0  P800 OAM ..."
            if re.search(r"\b(?:OAM|P800|R200|R300|K100|XPU)\b", line) or re.search(
                r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d", line
            ):
                idx = int(card[1])
        mem = re.search(r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB\s*\|\s*(\d+)%", line)
        if mem:
            if idx is None or idx in devices or int(mem[2]) == 0:
                raise ValueError("Invalid memory row")
            devices[idx] = (int(mem[1]), int(mem[2]), int(mem[3]), set())
            idx = None
    if not devices:
        raise ValueError("No XPU cards found in snapshot")
    expected = set(range(len(devices)))
    if set(devices) != expected:
        raise ValueError(f"Non-contiguous XPU indices: {sorted(devices)}")
    rows = 0
    for line in table.splitlines():
        if re.match(r"^\|\s*\d", line):
            m = re.match(r"^\|\s*(\d+)\s+\S+\s+\S+\s+(\d+)\s+", line)
            if not m or int(m[1]) not in devices:
                raise ValueError("Unknown process row")
            devices[int(m[1])][3].add(int(m[2]))
            rows += 1
    if not rows and "No running processes found" not in table:
        raise ValueError("Incomplete process table")
    return devices


def parse_nvidia(gpu_csv, app_csv=""):
    """Parse nvidia-smi CSV telemetry for any N >= 1 NVIDIA GPUs."""
    devices = {}
    uuid_to_idx = {}
    for raw in gpu_csv.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            raise ValueError(f"Malformed nvidia-smi GPU row: {line!r}")
        idx = int(parts[0])
        gpu_uuid = parts[1]
        used_mib = int(float(parts[2]))
        total_mib = int(float(parts[3]))
        util = int(float(parts[4])) if parts[4].replace(".", "", 1).isdigit() else 0
        if idx in devices or total_mib <= 0:
            raise ValueError(f"Invalid nvidia-smi memory row: {line!r}")
        devices[idx] = (used_mib, total_mib, util, set())
        uuid_to_idx[gpu_uuid] = idx
    if not devices:
        raise ValueError("No NVIDIA GPUs found in snapshot")
    for raw in app_csv.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        gpu_uuid, pid_str = parts[0], parts[1]
        if gpu_uuid in uuid_to_idx and pid_str.isdigit():
            devices[uuid_to_idx[gpu_uuid]][3].add(int(pid_str))
    return devices


def parse(text, backend="xpu", app_csv=""):
    """Backward-compatible snapshot parser."""
    if backend == "nvidia":
        return parse_nvidia(text, app_csv)
    return parse_xpu(text)


def snapshot(backend=None):
    """Capture a live device telemetry snapshot using nvidia-smi or xpu-smi."""
    global GPUS
    active_backend = resolve_backend(backend)
    if active_backend == "nvidia":
        gpu_csv = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
        )
        app_csv = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
        )
        devices = parse_nvidia(gpu_csv, app_csv)
    else:
        devices = parse_xpu(subprocess.check_output(["xpu-smi"], text=True, timeout=4))
    GPUS = tuple(sorted(devices))
    return devices


def card_free(dev):
    used_mib, _total_mib, util, pids = dev
    return not pids and used_mib <= MAX_IDLE_MIB and util == 0


def free(devices, cards_list):
    return all(i in devices and card_free(devices[i]) for i in cards_list)


def card_external_busy(dev, own_pid=None):
    used_mib, _total_mib, util, pids = dev
    own = {own_pid} if own_pid is not None else set()
    if pids - own:
        return True
    return bool(own_pid is None and (used_mib > MAX_IDLE_MIB or util > 0))


COMPUTE_PROC_RE = re.compile(
    r"^(python(\d+(\.\d+)*)?|torchrun|deepspeed|accelerate|vllm|sglang|pytest|ray|horovodrun)$"
)


def _proc_ppid(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
        return int(text[1])
    except (OSError, IndexError, ValueError):
        return None


def descendant_pids(root_pids):
    """Return root_pids plus all Linux descendant PIDs."""
    found = set(root_pids)
    if not found or sys.platform != "linux" or not os.path.isdir("/proc"):
        return found
    children = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return found
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        ppid = _proc_ppid(pid)
        if ppid is not None:
            children.setdefault(ppid, []).append(pid)
    stack = list(found)
    while stack:
        parent = stack.pop()
        for child in children.get(parent, ()):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def scan_compute_procs(ignore_pids):
    """Best-effort scan of Linux /proc for newly launched Python/ML workloads."""
    if sys.platform != "linux" or not os.path.isdir("/proc"):
        return set()
    found = set()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return found
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in ignore_pids:
            continue
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        argv = [part.decode("utf-8", "ignore") for part in raw.split(b"\x00") if part]
        if not argv:
            continue
        if any(os.path.basename(arg) in SCHEDULER_SCRIPTS for arg in argv[1:4]):
            continue
        exe = os.path.basename(argv[0]).lower()
        if COMPUTE_PROC_RE.match(exe):
            found.add(pid)
    return found


def addr(key):
    if sys.platform != "linux":
        raise RuntimeError("Run this command on a Linux compute Pod")
    return PREFIX + str(os.getuid()) + "." + str(key)


def claim(key):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        sock.bind(addr(key))
    except (RuntimeError, OSError) as exc:
        sock.close()
        if isinstance(exc, OSError) and exc.errno == errno.EADDRINUSE:
            raise RuntimeError(f"Already reserved: {key}") from exc
        raise
    return sock


def active(key):
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        code = sock.connect_ex(addr(key))
        if code in (errno.ECONNREFUSED, errno.ENOENT):
            return False
        if code:
            raise OSError(code, os.strerror(code))
        return True


def requested(gpus=None):
    return [i for i in (gpus if gpus is not None else GPUS) if active(i)]


def active_workers(gpus=None):
    return [i for i in (gpus if gpus is not None else GPUS) if active(f"worker.{i}")]


def active_boosters(gpus=None):
    return [i for i in (gpus if gpus is not None else GPUS) if active(f"boost.{i}")]


def cards(spec, max_gpu=15):
    group = set()
    for block in spec.split(","):
        m = re.fullmatch(r"(\d{1,2})(?:-(\d{1,2}))?", block.strip())
        if not m:
            raise ValueError("Use 0, 1-7, 0-7 or comma-separated GPU IDs")
        lo, hi = int(m[1]), int(m[2] or m[1])
        if lo > hi or hi > max_gpu:
            raise ValueError(f"GPU IDs out of range 0..{max_gpu}: {spec!r}")
        group.update(range(lo, hi + 1))
    return sorted(group)


@contextmanager
def reserve(ids):
    """All-or-nothing, in physical device order. Close partial acquisitions."""
    with ExitStack() as stack:
        locks = [stack.enter_context(claim(i)) for i in sorted(set(ids))]
        yield locks


def released(devices, ids):
    return (
        devices is not None
        and free(devices, ids)
        and not any(active(f"worker.{i}") or active(f"boost.{i}") for i in ids)
    )


def signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False


def drain_group(proc, grace=5.0):
    """A session leader may exit before its children. Keep the PGID until empty."""
    deadline = time.monotonic() + grace
    if not signal_group(proc.pid, signal.SIGTERM):
        proc.poll()
        return
    while True:
        if proc.poll() is not None:
            try:
                while os.waitpid(-proc.pid, os.WNOHANG)[0]:
                    pass
            except ChildProcessError:
                pass
        if not signal_group(proc.pid, 0):
            return
        if time.monotonic() >= deadline:
            signal_group(proc.pid, signal.SIGKILL)
        time.sleep(0.05)


def subreaper():
    if sys.platform == "linux":
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "Cannot supervise descendants")


def run(ids, command, backend=None):
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("Missing foreground command")
    with ExitStack() as stack:
        locks = stack.enter_context(reserve(ids))
        deadline = time.monotonic() + 60
        clear = 0
        log(f"Priority requested on {ids}. Waiting for GPU release.")
        while time.monotonic() < deadline:
            try:
                ready = released(snapshot(backend), ids)
            except (ValueError, subprocess.SubprocessError, OSError):
                ready = False
            if ready and time.monotonic() < deadline:
                clear += 1
                if clear == 2:
                    break
            else:
                clear = 0
            time.sleep(0.5)
        else:
            raise RuntimeError("GPUs are not clear. Check SMI tool. Command not started.")
        subreaper()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, ids)))
        log("Released. Starting foreground job.")
        proc = subprocess.Popen(
            command,
            env=env,
            start_new_session=True,
            pass_fds=tuple(sock.fileno() for sock in locks),
        )
        try:
            rc = proc.wait()
        finally:
            drain_group(proc)
        return rc if rc >= 0 else 128 - rc


def _stdin_closed():
    return bool(select.select([sys.stdin], [], [], 0)[0])


def yielding(gpu_id):
    return _stdin_closed() or active(gpu_id) or active("stop")


def boost_yielding(gpu_id):
    return _stdin_closed() or active("stop") or (not active(gpu_id))


def _sleep_interruptible(gpu_id, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if yielding(gpu_id):
            return True
        time.sleep(min(0.1, max(0.0, end - time.monotonic())))
    return False


def _allocate_memory(torch, device, mem_ratio, gpu_id):
    """Allocate chunked buffers on device until total used memory reaches mem_ratio."""
    hold = []
    if mem_ratio <= 0 or yielding(gpu_id):
        return hold
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    target_used = int(total_bytes * mem_ratio)
    cur_used = total_bytes - free_bytes
    need = target_used - cur_used
    chunk = 512 * 1024 * 1024
    min_chunk = 64 * 1024 * 1024
    for _ in range(MAX_ALLOCATIONS):
        if need < min_chunk or yielding(gpu_id):
            return hold
        alloc = min(chunk, need)
        try:
            buf = torch.empty(alloc, dtype=torch.uint8, device=device)
            buf.zero_()
            hold.append(buf)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                chunk //= 2
                if chunk < min_chunk:
                    break
                continue
            raise
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        previous = cur_used
        cur_used = total_bytes - free_bytes
        if cur_used <= previous:
            break
        need = target_used - cur_used
    return hold


def worker_loop(gpu_id, mem_ratio, matmul_size, mode=DEFAULT_STANDBY_MODE):
    """Hold target memory ratio and run steady or realistic wave compute until signaled."""
    if mode not in ("steady", "wave"):
        raise ValueError(f"Unsupported standby mode: {mode!r}")
    rng = random.Random(os.getpid() ^ (gpu_id << 8))
    with claim(f"worker.{gpu_id}"):
        if yielding(gpu_id):
            return
        import torch

        if yielding(gpu_id):
            return
        if not torch.cuda.is_available():
            raise RuntimeError(f"Accelerator unavailable in worker for GPU {gpu_id}")
        device = torch.device("cuda:0")
        with torch.inference_mode():
            if yielding(gpu_id):
                return
            n = matmul_size
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            a = torch.randn((n, n), device=device, dtype=dtype)
            if yielding(gpu_id):
                return
            b = torch.randn((n, n), device=device, dtype=dtype)
            if yielding(gpu_id):
                return
            out = torch.empty((n, n), device=device, dtype=dtype)
            torch.matmul(a, b, out=out)
            torch.cuda.synchronize(device)

            effective_ratio = mem_ratio
            if mode == "wave" and mem_ratio > 0.15:
                effective_ratio = max(0.10, min(0.92, mem_ratio + rng.uniform(-0.06, 0.02)))
            hold = _allocate_memory(torch, device, effective_ratio, gpu_id)
            if yielding(gpu_id):
                return
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            used_mib = (total_bytes - free_bytes) // (1024 * 1024)
            total_mib = total_bytes // (1024 * 1024)
            pct = 100.0 * (total_bytes - free_bytes) / max(1, total_bytes)
            log(
                f"GPU {gpu_id} standby active ({mode}): {used_mib}/{total_mib} MiB "
                f"({pct:.1f}%), matmul={n} {str(dtype).split('.')[-1]}"
            )

            next_lock_check = time.monotonic() + 0.5
            wave_burst_end = time.monotonic() + rng.uniform(14.0, 28.0)
            while True:
                if _stdin_closed():
                    break
                now = time.monotonic()
                if now >= next_lock_check:
                    if active(gpu_id) or active("stop"):
                        break
                    next_lock_check = now + 0.5
                steps = 8 if mode == "steady" else rng.randint(4, 10)
                for _ in range(steps):
                    torch.matmul(a, b, out=out)
                torch.cuda.synchronize(device)
                if mode == "wave" and time.monotonic() >= wave_burst_end:
                    # Brief pause simulating dataloader / checkpoint I/O
                    if _sleep_interruptible(gpu_id, rng.uniform(1.2, 3.2)):
                        break
                    wave_burst_end = time.monotonic() + rng.uniform(14.0, 28.0)
            del hold, a, b, out


def boost_worker_loop(gpu_id, matmul_size, duty):
    """Low-VRAM duty-cycled compute filler co-located with a low-util managed job."""
    with claim(f"boost.{gpu_id}"):
        if boost_yielding(gpu_id):
            return
        import torch

        if boost_yielding(gpu_id):
            return
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA/XPU unavailable in boost worker for GPU {gpu_id}")
        device = torch.device("cuda:0")
        duty = max(0.10, min(0.90, float(duty)))
        cycle = 0.20
        busy_target = cycle * duty
        with torch.inference_mode():
            if boost_yielding(gpu_id):
                return
            n = matmul_size
            try:
                a = torch.randn((n, n), device=device, dtype=torch.bfloat16)
                if boost_yielding(gpu_id):
                    return
                b = torch.randn((n, n), device=device, dtype=torch.bfloat16)
                if boost_yielding(gpu_id):
                    return
                out = torch.empty((n, n), device=device, dtype=torch.bfloat16)
                torch.matmul(a, b, out=out)
                torch.cuda.synchronize(device)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    log(f"GPU {gpu_id} util-boost OOM on init, yielding safely")
                    return
                raise

            log(f"GPU {gpu_id} util-boost active: matmul={n} bf16 duty={duty:.2f} (no extra VRAM hold)")
            next_lock_check = time.monotonic() + 0.5
            while True:
                if _stdin_closed():
                    break
                now = time.monotonic()
                if now >= next_lock_check:
                    if active("stop") or not active(gpu_id):
                        break
                    next_lock_check = now + 0.5
                t0 = time.monotonic()
                try:
                    while (time.monotonic() - t0) < busy_target:
                        for _ in range(4):
                            torch.matmul(a, b, out=out)
                        torch.cuda.synchronize(device)
                        if _stdin_closed():
                            return
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        log(f"GPU {gpu_id} util-boost OOM during loop, yielding safely")
                        break
                    raise
                elapsed = max(0.001, time.monotonic() - t0)
                rest = max(0.01, (elapsed / duty) - elapsed)
                end_sleep = time.monotonic() + min(rest, 0.5)
                while time.monotonic() < end_sleep:
                    if _stdin_closed():
                        return
                    time.sleep(min(0.02, end_sleep - time.monotonic()))
            del a, b, out


def reap_many(children, fast=False):
    for proc in children:
        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
    if not fast:
        wait_batch(children, 1.5)
    for proc in children:
        if proc.poll() is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
    if not fast:
        wait_batch(children, 1.5)


def wait_batch(children, timeout):
    deadline = time.monotonic() + timeout
    for proc in children:
        try:
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            continue


def spawn_worker(gpu_id, mem_ratio, matmul_size, mode=DEFAULT_STANDBY_MODE):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return subprocess.Popen(
        [
            sys.executable,
            "-Bu",
            str(Path(__file__).resolve()),
            "_worker",
            "--gpu",
            str(gpu_id),
            "--mem-ratio",
            f"{mem_ratio:.4f}",
            "--matmul-size",
            str(matmul_size),
            "--mode",
            mode,
        ],
        stdin=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )


def spawn_boost_worker(gpu_id, matmul_size, duty):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return subprocess.Popen(
        [
            sys.executable,
            "-Bu",
            str(Path(__file__).resolve()),
            "_boost_worker",
            "--gpu",
            str(gpu_id),
            "--matmul-size",
            str(matmul_size),
            "--duty",
            f"{duty:.3f}",
        ],
        stdin=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )


class Sampler:
    """Only use completed, distinct snapshots. Never wait for SMI in a tick."""

    def __init__(self, backend=None):
        self.backend = backend
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.started = -float("inf")

    def poll(self, now):
        sample = None
        if self.future is not None and self.future.done():
            try:
                sample = (self.started, self.future.result())
            except (ValueError, subprocess.SubprocessError, OSError, RuntimeError) as exc:
                log(f"SMI unavailable: {exc}")
                sample = (self.started, None)
            self.future = None
        if self.future is None and now >= self.started + POLL_SMI:
            self.started = now
            self.future = self.executor.submit(snapshot, self.backend)
        return sample

    def close(self):
        self.executor.shutdown(wait=False)


def compute_cards(pid, gpus=None):
    all_gpus = set(gpus if gpus is not None else GPUS)
    try:
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        mask = next(s for s in env if s.startswith(b"CUDA_VISIBLE_DEVICES="))
        value = mask.split(b"=", 1)[1].decode("ascii")
        if value in ("", "-1"):
            return set()
        return set(cards(value, max_gpu=max(all_gpus) if all_gpus else 7)) & all_gpus
    except (StopIteration, OSError, ValueError):
        return all_gpus


class WorkerPool:
    """Shared by watch and daemon. Supports dynamic GPU counts, steady/wave standby, and low-util boost."""

    def __init__(
        self,
        quiet,
        ratio,
        size,
        mode=DEFAULT_STANDBY_MODE,
        gpus=None,
        util_boost=True,
        util_floor=DEFAULT_UTIL_FLOOR,
        boost_quiet=DEFAULT_BOOST_QUIET,
        boost_duty=DEFAULT_BOOST_DUTY,
        boost_size=DEFAULT_BOOST_MATMUL_SIZE,
    ):
        self.quiet, self.ratio, self.size, self.mode = quiet, ratio, size, mode
        self.gpus = tuple(gpus) if gpus is not None else GPUS
        self.util_boost = bool(util_boost)
        self.util_floor = int(util_floor)
        self.boost_quiet = int(boost_quiet)
        self.boost_duty = float(boost_duty)
        self.boost_size = int(boost_size)
        self.workers = {}
        self.retiring = {}
        self.boosters = {}
        self.retiring_boosters = {}
        self.idle = {}
        self.healthy = {}
        self.low_util_since = {}
        self.high_util_since = {}
        self.boost_healthy = {}
        self.failures = dict.fromkeys(self.gpus, 0)
        self.retry = dict.fromkeys(self.gpus, 0)
        self.boost_failures = dict.fromkeys(self.gpus, 0)
        self.boost_retry = dict.fromkeys(self.gpus, 0)
        self.boost_cooldown = dict.fromkeys(self.gpus, 0)
        self.hold_until = dict.fromkeys(self.gpus, 0)
        self.seen = scan_compute_procs({os.getpid()})
        self.external = set()
        self.smi_errors = 0

    def sync_gpus(self, devices):
        if devices is None:
            return
        cur = tuple(sorted(devices))
        if cur != self.gpus:
            self.gpus = cur
            for i in cur:
                self.failures.setdefault(i, 0)
                self.retry.setdefault(i, 0)
                self.boost_failures.setdefault(i, 0)
                self.boost_retry.setdefault(i, 0)
                self.boost_cooldown.setdefault(i, 0)
                self.hold_until.setdefault(i, 0)

    def stop(self, ids, fast=True):
        children = []
        for i in sorted(ids):
            self.idle.pop(i, None)
            self.healthy.pop(i, None)
            if i in self.workers:
                proc = self.workers.pop(i)
                children.append(proc)
                self.retiring[i] = proc
        if children:
            reap_many(children, fast=fast)

    def stop_boost(self, ids, fast=True):
        children = []
        for i in sorted(ids):
            self.low_util_since.pop(i, None)
            self.high_util_since.pop(i, None)
            self.boost_healthy.pop(i, None)
            if i in self.boosters:
                proc = self.boosters.pop(i)
                children.append(proc)
                self.retiring_boosters[i] = proc
        if children:
            reap_many(children, fast=fast)

    def close(self):
        self.stop(list(self.workers), fast=False)
        self.stop_boost(list(self.boosters), fast=False)
        wait_batch(list(self.retiring.values()) + list(self.retiring_boosters.values()), 1.5)

    def failed(self, i, now, reason):
        self.failures[i] = self.failures.get(i, 0) + 1
        delay = min(MAX_BACKOFF, 5 * 2 ** min(self.failures[i] - 1, 6))
        self.retry[i] = now + delay
        log(f"Worker {i} failed ({reason}), retry in {delay}s")

    def boost_failed(self, i, now, reason):
        self.boost_failures[i] = self.boost_failures.get(i, 0) + 1
        delay = min(MAX_BACKOFF, 15 * 2 ** min(self.boost_failures[i] - 1, 5))
        self.boost_retry[i] = now + delay
        log(f"Util-boost {i} failed ({reason}), retry in {delay}s")

    def quick(self, now, reserved, managed):
        for i, proc in list(self.retiring.items()):
            if proc.poll() is not None:
                del self.retiring[i]
        for i, proc in list(self.retiring_boosters.items()):
            if proc.poll() is not None:
                del self.retiring_boosters[i]
        self.stop(reserved)
        for i, proc in list(self.workers.items()):
            rc = proc.poll()
            if rc is not None:
                del self.workers[i]
                self.healthy.pop(i, None)
                if rc:
                    self.failed(i, now, rc)
        for i, proc in list(self.boosters.items()):
            rc = proc.poll()
            if rc is not None:
                del self.boosters[i]
                self.boost_healthy.pop(i, None)
                self.high_util_since.pop(i, None)
                if rc:
                    self.boost_failed(i, now, rc)
        own_roots = (
            {os.getpid()}
            | {p.pid for p in self.workers.values()}
            | {p.pid for p in self.retiring.values()}
            | {p.pid for p in self.boosters.values()}
            | {p.pid for p in self.retiring_boosters.values()}
        )
        ignored = descendant_pids(own_roots)
        current = scan_compute_procs(ignored)
        for pid in current - self.seen:
            mask = compute_cards(pid, self.gpus)
            mask = mask - managed.get(pid, set())
            for i in mask:
                self.hold_until[i] = now + self.quiet
        self.seen = current
        held = {i for i in self.gpus if now < self.hold_until.get(i, 0)}
        self.stop(held)
        return held

    def observe(self, devices, reserved, managed):
        if devices is None:
            self.smi_errors += 1
            self.healthy.clear()
            self.idle.clear()
            self.low_util_since.clear()
            self.high_util_since.clear()
            if self.smi_errors >= SMI_YIELD_FAILS:
                self.stop(self.gpus)
                self.stop_boost(self.gpus)
            return set(self.gpus)
        self.sync_gpus(devices)
        self.smi_errors = 0
        external = set()
        for i in self.gpus:
            used, _, util, pids = devices[i]
            worker = self.workers.get(i)
            booster = self.boosters.get(i)
            own = set()
            if worker:
                own.add(worker.pid)
            if booster:
                own.add(booster.pid)
            own.update(pid for pid in pids if i in managed.get(pid, ()))
            if pids - own or (not own and (used > MAX_IDLE_MIB or util)):
                external.add(i)
        self.stop(self.gpus if external - reserved - self.external else external)
        self.external = external
        return external

    def manage_boost(self, now, devices, boostable_gpus):
        """Co-locate lightweight compute filler on managed GPUs stuck below util_floor."""
        if not self.util_boost or devices is None:
            self.stop_boost(self.gpus)
            return
        self.sync_gpus(devices)
        eligible = set(boostable_gpus) & set(self.gpus)
        self.stop_boost(set(self.gpus) - eligible)
        for i in sorted(eligible):
            used_mib, total_mib, util, pids = devices[i]
            free_mib = max(0, total_mib - used_mib)
            mem_ratio = used_mib / max(1, total_mib)
            if i in self.boosters:
                if mem_ratio >= BOOST_STOP_MEM_RATIO or free_mib < BOOST_STOP_FREE_MIB:
                    log(
                        f"GPU {i} util-boost yielding (VRAM {used_mib}/{total_mib} MiB, "
                        f"{mem_ratio * 100:.1f}%, free={free_mib} MiB)"
                    )
                    self.stop_boost([i], fast=True)
                    self.boost_cooldown[i] = now + 60
                    continue
                if util >= BOOST_HIGH_UTIL:
                    if now - self.high_util_since.setdefault(i, now) >= BOOST_HIGH_HOLD:
                        log(
                            f"GPU {i} util-boost yielding (util={util}% >= {BOOST_HIGH_UTIL}% "
                            f"for {BOOST_HIGH_HOLD}s)"
                        )
                        self.stop_boost([i], fast=True)
                        self.boost_cooldown[i] = now + 30
                    continue
                self.high_util_since.pop(i, None)
                if self.boosters[i].pid not in pids:
                    self.boost_healthy.pop(i, None)
                elif now - self.boost_healthy.setdefault(i, now) >= HEALTHY_SECONDS:
                    self.boost_failures[i] = 0
                continue

            self.high_util_since.pop(i, None)
            if (
                i in self.retiring_boosters
                or now < self.boost_retry.get(i, 0)
                or now < self.boost_cooldown.get(i, 0)
            ):
                self.low_util_since.pop(i, None)
                continue
            vram_ok = (mem_ratio <= BOOST_START_MEM_RATIO) and (free_mib >= BOOST_START_FREE_MIB)
            if util < self.util_floor and vram_ok:
                if now - self.low_util_since.setdefault(i, now) >= self.boost_quiet:
                    self.low_util_since.pop(i, None)
                    if (
                        not active(i)
                        or active("stop")
                        or active(f"boost.{i}")
                        or active(f"worker.{i}")
                    ):
                        continue
                    try:
                        log(
                            f"GPU {i} low util ({util}% < {self.util_floor}% for {self.boost_quiet}s, "
                            f"free={free_mib} MiB); starting util-boost"
                        )
                        self.boosters[i] = spawn_boost_worker(i, self.boost_size, self.boost_duty)
                    except (OSError, subprocess.SubprocessError) as exc:
                        self.boost_failed(i, now, exc)
            else:
                self.low_util_since.pop(i, None)

    def fill(self, now, devices, busy):
        self.sync_gpus(devices)
        for i in self.gpus:
            if i in busy or i in self.retiring or now < self.retry.get(i, 0):
                self.idle.pop(i, None)
            elif i in self.workers:
                if self.workers[i].pid not in devices[i][3]:
                    self.healthy.pop(i, None)
                elif now - self.healthy.setdefault(i, now) >= HEALTHY_SECONDS:
                    self.failures[i] = 0
            elif not card_free(devices[i]):
                self.idle.pop(i, None)
            elif now - self.idle.setdefault(i, now) >= self.quiet:
                self.idle.pop(i, None)
                if active(i) or active("stop") or active(f"worker.{i}"):
                    continue
                try:
                    self.workers[i] = spawn_worker(i, self.ratio, self.size, self.mode)
                except (OSError, subprocess.SubprocessError) as exc:
                    self.failed(i, now, exc)


def check_boost_config(util_floor, boost_quiet, boost_duty, boost_size):
    if not (
        1 <= util_floor <= 95
        and 10 <= boost_quiet <= 3600
        and 0.10 <= boost_duty <= 0.90
        and 256 <= boost_size <= 8192
    ):
        raise ValueError(
            "Expected util-floor=1..95, boost-quiet=10..3600, boost-duty=0.10..0.90, boost-matmul-size=256..8192"
        )


def check_config(quiet, mem_ratio, matmul_size, mode=DEFAULT_STANDBY_MODE):
    if not (5 <= quiet <= 1800 and 0 <= mem_ratio <= 0.95 and 256 <= matmul_size <= 16384):
        raise ValueError("Expected quiet=5..1800, mem-ratio=0..0.95, matmul-size=256..16384")
    if mode not in ("steady", "wave"):
        raise ValueError("Expected standby mode in ('steady', 'wave')")
    cvd = os.getenv("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() != "":
        expected_csv = ",".join(map(str, GPUS))
        if cvd != expected_csv:
            raise RuntimeError("Unset CUDA_VISIBLE_DEVICES so the full node is visible")


def watch(minutes, quiet, mem_ratio, matmul_size, mode=DEFAULT_STANDBY_MODE, backend=None):
    if not 0 <= minutes <= 10080:
        raise ValueError("Use 0 (forever) or 1-10080 minutes")
    devices0 = snapshot(backend)
    check_config(quiet, mem_ratio, matmul_size, mode)
    with claim("watch"):
        end = float("inf") if minutes == 0 else time.monotonic() + minutes * 60
        pool = WorkerPool(quiet, mem_ratio, matmul_size, mode=mode, gpus=sorted(devices0))
        sampler = Sampler(backend=backend)
        try:
            while time.monotonic() < end and not active("stop"):
                now = time.monotonic()
                reserved = set(requested(pool.gpus))
                held = pool.quick(now, reserved, {})
                sample = sampler.poll(now)
                if sample is not None:
                    _, devices = sample
                    external = pool.observe(devices, reserved, {})
                    if devices and now + 10 < end:
                        pool.fill(now, devices, reserved | external | held)
                time.sleep(POLL_LOCK)
        finally:
            sampler.close()
            pool.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "nvidia", "xpu"), default=BACKEND)
    subs = parser.add_subparsers(dest="cmd")

    w = subs.add_parser("watch")
    w.add_argument("--minutes", type=int, default=DEFAULT_MINUTES)
    w.add_argument("--quiet", type=int, default=DEFAULT_QUIET)
    w.add_argument("--mem-ratio", type=float, default=DEFAULT_MEM_RATIO)
    w.add_argument("--matmul-size", type=int, default=DEFAULT_MATMUL_SIZE)
    w.add_argument("--mode", choices=("steady", "wave"), default=DEFAULT_STANDBY_MODE)

    r = subs.add_parser("run")
    r.add_argument("devices")
    r.add_argument("command", nargs=argparse.REMAINDER)

    wk = subs.add_parser("_worker")
    wk.add_argument("--gpu", type=int, required=True)
    wk.add_argument("--mem-ratio", type=float, default=DEFAULT_MEM_RATIO)
    wk.add_argument("--matmul-size", type=int, default=DEFAULT_MATMUL_SIZE)
    wk.add_argument("--mode", choices=("steady", "wave"), default=DEFAULT_STANDBY_MODE)

    bw = subs.add_parser("_boost_worker")
    bw.add_argument("--gpu", type=int, required=True)
    bw.add_argument("--matmul-size", type=int, default=DEFAULT_BOOST_MATMUL_SIZE)
    bw.add_argument("--duty", type=float, default=DEFAULT_BOOST_DUTY)

    for name in ("status", "stop"):
        subs.add_parser(name)

    args = parser.parse_args(argv)
    if args.cmd is None:
        watch(DEFAULT_MINUTES, DEFAULT_QUIET, DEFAULT_MEM_RATIO, DEFAULT_MATMUL_SIZE, backend=args.backend)
    elif args.cmd == "watch":
        watch(args.minutes, args.quiet, args.mem_ratio, args.matmul_size, args.mode, backend=args.backend)
    elif args.cmd == "run":
        return run(cards(args.devices), args.command, backend=args.backend)
    elif args.cmd == "_worker":
        worker_loop(args.gpu, args.mem_ratio, args.matmul_size, args.mode)
    elif args.cmd == "_boost_worker":
        boost_worker_loop(args.gpu, args.matmul_size, args.duty)
    elif args.cmd == "stop":
        with claim("stop"):
            for _ in range(100):
                if not active("watch") and not active_workers() and not active_boosters():
                    log("Standby off. Foreground processes unchanged.")
                    return 0
                time.sleep(0.25)
            raise RuntimeError("Timed out. Check the watcher terminal.")
    else:
        devs = snapshot(args.backend)
        gpus = tuple(sorted(devs))
        print(
            "backend:",
            resolve_backend(args.backend),
            "watch:",
            active("watch"),
            "standby_gpus:",
            active_workers(gpus),
            "boost_gpus:",
            active_boosters(gpus),
            "reserved:",
            requested(gpus),
        )
        for i, (used_mib, total_mib, util, pids) in sorted(devs.items()):
            pct = 100.0 * used_mib / max(1, total_mib)
            print(f"GPU {i}: {used_mib}/{total_mib} MiB ({pct:.1f}%), {util}%, PIDs {sorted(pids)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Stopped: {exc}")
