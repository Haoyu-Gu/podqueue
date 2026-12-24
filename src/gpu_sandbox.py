"""OS-level privilege drop, mount-namespace filesystem isolation, entrypoint/env
validation, and audit logging for GPU scheduled workloads.

Python 3.8+ compatible, stdlib only.
"""

import ctypes
import datetime
import errno
import json
import os
import pwd
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_RUN_UID = int(os.environ.get("FSSCHED_SANDBOX_UID", "1000"))
DEFAULT_RUN_GID = int(os.environ.get("FSSCHED_SANDBOX_GID", "100"))
DEFAULT_SHARED_ROOT = "/mnt/shared"
DEFAULT_USER_ROOT = "/mnt/shared/user"
DEFAULT_ALLOWED_CODE_ROOTS = (
    "/mnt/shared/user/code",
)
DEFAULT_ALLOWED_WRITE_ROOTS = (
    "/mnt/shared/user/outputs",
)
DEFAULT_PROTECTED_PATHS = (
    "/mnt/shared/user/code/fs-gpu-scheduler",
    "/mnt/shared/user/fs_gpu_queue",
)

# Linux syscall/ioctl constants
CLONE_NEWNS = 0x00020000
MS_RDONLY = 1
MS_NOSUID = 2
MS_NODEV = 4
MS_REMOUNT = 32
MS_BIND = 4096
MS_MOVE = 8192
MS_REC = 16384
MS_SLAVE = 1 << 19
MNT_DETACH = 2
PR_SET_NO_NEW_PRIVS = 38

# Safe environment variable prefixes / exact names inherited by job payloads
SAFE_ENV_EXACT = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "TERM",
        "CONDA_DEFAULT_ENV",
        "CONDA_PREFIX",
        "CONDA_PYTHON_EXE",
        "CONDA_SHLVL",
        "PYTHONUNBUFFERED",
        "PYTHONIOENCODING",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TOKENIZERS_PARALLELISM",
    }
)
SAFE_ENV_PREFIXES = (
    "CUDA_",
    "XPU_",
    "XMLIR_",
    "BKCL_",
    "XCCL_",
    "NCCL_",
    "TORCH_",
    "HF_",
    "TRANSFORMERS_",
    "GPU_",
)

# Explicitly forbidden user-supplied env keys (dynamic loader / shell / python hijack)
FORBIDDEN_ENV_KEYS = frozenset(
    {
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "LD_DEBUG",
        "LD_CONFIG",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "BASH_ENV",
        "ENV",
        "IFS",
        "CDPATH",
        "GLOBIGNORE",
        "PROMPT_COMMAND",
        "SHELLOPTS",
        "BASHOPTS",
        "HOME",
        "USER",
        "LOGNAME",
        "SUDO_COMMAND",
        "SUDO_USER",
    }
)

# Shell metacharacters forbidden in strict string command mode
SHELL_META_RE = re.compile(r"[;&|`$<>()\n\r]")

# Permitted interpreter basenames
ALLOWED_PYTHON_RE = re.compile(r"^python(\d+(\.\d+)*)?$")
ALLOWED_SHELL_RUNNERS = frozenset({"bash", "sh"})
ALLOWED_TOOL_RUNNERS = frozenset({"torchrun", "pytest"})


class SecurityPolicyError(ValueError):
    """Raised when a job violates sandbox, path, entrypoint, or privilege policy."""


@dataclass
class SandboxPolicy:
    run_uid: int = DEFAULT_RUN_UID
    run_gid: int = DEFAULT_RUN_GID
    isolation_mode: str = "strict"  # "strict" (mount_ns + drop_priv) or "user-only" (drop_priv only)
    allow_root: bool = False
    shared_root: str = DEFAULT_SHARED_ROOT
    allowed_code_roots: Tuple[str, ...] = DEFAULT_ALLOWED_CODE_ROOTS
    allowed_write_roots: Tuple[str, ...] = DEFAULT_ALLOWED_WRITE_ROOTS
    protected_paths: Tuple[str, ...] = DEFAULT_PROTECTED_PATHS
    allowed_executables: Tuple[str, ...] = ()
    strict_entrypoint: bool = True

    def to_dict(self) -> dict:
        return {
            "run_uid": self.run_uid,
            "run_gid": self.run_gid,
            "isolation_mode": self.isolation_mode,
            "allow_root": self.allow_root,
            "shared_root": self.shared_root,
            "allowed_code_roots": list(self.allowed_code_roots),
            "allowed_write_roots": list(self.allowed_write_roots),
            "protected_paths": list(self.protected_paths),
            "allowed_executables": list(self.allowed_executables),
            "strict_entrypoint": self.strict_entrypoint,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SandboxPolicy":
        return cls(
            run_uid=int(data.get("run_uid", DEFAULT_RUN_UID)),
            run_gid=int(data.get("run_gid", DEFAULT_RUN_GID)),
            isolation_mode=str(data.get("isolation_mode", "strict")),
            allow_root=bool(data.get("allow_root", False)),
            shared_root=str(data.get("shared_root", DEFAULT_SHARED_ROOT)),
            allowed_code_roots=tuple(data.get("allowed_code_roots", DEFAULT_ALLOWED_CODE_ROOTS)),
            allowed_write_roots=tuple(data.get("allowed_write_roots", DEFAULT_ALLOWED_WRITE_ROOTS)),
            protected_paths=tuple(data.get("protected_paths", DEFAULT_PROTECTED_PATHS)),
            allowed_executables=tuple(data.get("allowed_executables", ())),
            strict_entrypoint=bool(data.get("strict_entrypoint", True)),
        )


def now_bj() -> str:
    tz = datetime.timezone(datetime.timedelta(hours=8))
    return datetime.datetime.now(tz).isoformat(timespec="seconds")


def real_path(path: str) -> Path:
    return Path(os.path.realpath(path))


def is_within(path: Path, roots: Sequence[str]) -> bool:
    for root in roots:
        if not root:
            continue
        r = real_path(root)
        try:
            path.relative_to(r)
            return True
        except ValueError:
            continue
    return False


def is_protected(path: Path, protected_paths: Sequence[str]) -> bool:
    for prot in protected_paths:
        if not prot:
            continue
        p = real_path(prot)
        try:
            path.relative_to(p)
            return True
        except ValueError:
            pass
        # Also forbid granting write access to an ancestor of a protected path!
        try:
            p.relative_to(path)
            return True
        except ValueError:
            pass
    return False


def validate_cwd(cwd: str, policy: SandboxPolicy) -> Path:
    if not cwd or "\0" in cwd:
        raise SecurityPolicyError("Missing or invalid working directory")
    resolved = real_path(cwd)
    if not resolved.is_dir():
        raise SecurityPolicyError(f"Working directory does not exist: {cwd}")
    allowed = tuple(policy.allowed_code_roots) + tuple(policy.allowed_write_roots)
    if not is_within(resolved, allowed):
        raise SecurityPolicyError(
            f"Working directory {resolved} is outside allowed roots {allowed}"
        )
    if is_protected(resolved, policy.protected_paths):
        # Allow reading code inside code/fs_gpu_scheduler as cwd only if it's a code root,
        # never allow queue dir as cwd.
        queue_like = [p for p in policy.protected_paths if "queue" in str(p)]
        if is_protected(resolved, queue_like):
            raise SecurityPolicyError(f"Working directory {resolved} points to protected queue")
    return resolved


def validate_output_dir(output_dir: str, policy: SandboxPolicy) -> Path:
    if not output_dir or "\0" in output_dir:
        raise SecurityPolicyError("Missing or invalid output_dir")
    # Reject path traversal before and after symlink resolution.
    raw = Path(output_dir)
    if not raw.is_absolute():
        raise SecurityPolicyError(f"output_dir must be absolute: {output_dir}")
    # Check every existing prefix for symlink escape
    resolved = real_path(output_dir)
    if not is_within(resolved, policy.allowed_write_roots):
        raise SecurityPolicyError(
            f"output_dir {resolved} is outside allowed write roots {policy.allowed_write_roots}"
        )
    if is_protected(resolved, policy.protected_paths):
        raise SecurityPolicyError(f"output_dir {resolved} overlaps protected path")
    # Forbid writing directly to the top-level write root (must be a job/experiment subdir)
    for root in policy.allowed_write_roots:
        if resolved == real_path(root):
            raise SecurityPolicyError(
                f"output_dir must be a subdirectory under {root}, not the root itself"
            )
    return resolved


def parse_and_validate_command(
    cmd, cwd: Path, policy: SandboxPolicy
) -> List[str]:
    """Validate executable entrypoint and convert command to direct argv (no shell)."""
    if isinstance(cmd, str):
        if "\0" in cmd or not cmd.strip():
            raise SecurityPolicyError("Empty or invalid command string")
        if policy.strict_entrypoint and SHELL_META_RE.search(cmd):
            raise SecurityPolicyError(
                "Shell metacharacters (;|&`$<>()) are forbidden in strict mode; "
                "use a script file under allowed code roots or pass --exec argv"
            )
        try:
            argv = shlex.split(cmd)
        except ValueError as exc:
            raise SecurityPolicyError(f"Malformed command string: {exc}") from exc
    elif isinstance(cmd, list):
        if not cmd or not all(isinstance(x, str) and "\0" not in x for x in cmd):
            raise SecurityPolicyError("Invalid argv command list")
        argv = list(cmd)
    else:
        raise SecurityPolicyError("Command must be string or list")

    if not argv or not argv[0]:
        raise SecurityPolicyError("Empty command argv")

    exe = argv[0]
    exe_base = os.path.basename(exe)

    # Disallow privilege escalation binaries unconditionally
    if exe_base in ("sudo", "su", "doas", "pkexec", "chroot", "nsenter", "unshare"):
        raise SecurityPolicyError(f"Forbidden executable: {exe_base}")

    if not policy.strict_entrypoint:
        if isinstance(cmd, str):
            return ["bash", "-c", cmd]
        return argv

    # Check if executable is explicitly whitelisted
    if policy.allowed_executables:
        resolved_exe = str(real_path(exe)) if os.path.sep in exe else exe_base
        if resolved_exe in policy.allowed_executables or exe_base in policy.allowed_executables:
            return argv

    # Case 1: Python interpreter
    if ALLOWED_PYTHON_RE.match(exe_base):
        # Forbid inline code injection flags (-c) unless explicitly allowed; require script or -m
        idx = 1
        while idx < len(argv) and argv[idx].startswith("-"):
            flag = argv[idx]
            if flag in ("-c", "--command"):
                raise SecurityPolicyError(
                    "Inline `python -c` is forbidden in strict mode; run a script under allowed code roots"
                )
            if flag == "-m":
                if idx + 1 >= len(argv):
                    raise SecurityPolicyError("Missing module after python -m")
                return argv
            idx += 1
        if idx >= len(argv):
            raise SecurityPolicyError("Python command must specify a script file or -m module")
        script = Path(argv[idx])
        script_path = script if script.is_absolute() else (cwd / script)
        resolved_script = real_path(str(script_path))
        if not is_within(resolved_script, policy.allowed_code_roots):
            raise SecurityPolicyError(
                f"Python script {resolved_script} is outside allowed code roots"
            )
        if is_protected(resolved_script, [p for p in policy.protected_paths if "queue" in str(p)]):
            raise SecurityPolicyError(f"Script {resolved_script} is inside protected queue")
        return argv

    # Case 2: bash/sh running an approved script file (no `-c`)
    if exe_base in ALLOWED_SHELL_RUNNERS:
        idx = 1
        while idx < len(argv) and argv[idx].startswith("-"):
            flag = argv[idx]
            if "c" in flag.lstrip("-"):
                raise SecurityPolicyError(
                    "Inline `bash -c` / `sh -c` is forbidden in strict mode; run a script file"
                )
            idx += 1
        if idx >= len(argv):
            raise SecurityPolicyError("Shell runner must specify a script file")
        script = Path(argv[idx])
        script_path = script if script.is_absolute() else (cwd / script)
        resolved_script = real_path(str(script_path))
        if not is_within(resolved_script, policy.allowed_code_roots):
            raise SecurityPolicyError(
                f"Shell script {resolved_script} is outside allowed code roots"
            )
        return argv

    # Case 3: Approved ML launcher (torchrun / pytest)
    if exe_base in ALLOWED_TOOL_RUNNERS:
        return argv

    # Case 4: Direct executable script located inside allowed_code_roots
    if os.path.sep in exe:
        exe_path = Path(exe) if Path(exe).is_absolute() else (cwd / exe)
        resolved_exe = real_path(str(exe_path))
        if is_within(resolved_exe, policy.allowed_code_roots):
            return argv

    raise SecurityPolicyError(
        f"Executable {exe!r} is not an approved entrypoint (use python/bash with a script under allowed code roots)"
    )


def sanitize_env(
    base_env: Dict[str, str],
    user_env: Dict[str, str],
    runtime_env: Dict[str, str],
    output_dir: Path,
) -> Dict[str, str]:
    """Build a minimal, sanitized environment for the job subprocess."""
    clean: Dict[str, str] = {}
    for k, v in base_env.items():
        if k in FORBIDDEN_ENV_KEYS:
            continue
        if k in SAFE_ENV_EXACT or any(k.startswith(p) for p in SAFE_ENV_PREFIXES):
            clean[k] = v

    for k, v in (user_env or {}).items():
        if not k or "=" in k or "\0" in k or "\0" in v:
            raise SecurityPolicyError(f"Invalid environment variable: {k!r}")
        if k in FORBIDDEN_ENV_KEYS or k.startswith("GPU_") or k.startswith("LD_"):
            raise SecurityPolicyError(f"Forbidden environment override: {k}")
        clean[k] = v

    # Force isolated writable HOME / TMPDIR / cache inside job output_dir
    tmp_dir = output_dir / ".tmp"
    cache_dir = output_dir / ".cache"
    clean["HOME"] = str(output_dir)
    clean["TMPDIR"] = str(tmp_dir)
    clean["XDG_CACHE_HOME"] = str(cache_dir)
    clean["GPU_OUTPUT_DIR"] = str(output_dir)
    clean.update(runtime_env)
    return clean


def _load_libc():
    return ctypes.CDLL("libc.so.6", use_errno=True)


def _apply_mount_isolation(policy: SandboxPolicy, writable_dirs: Sequence[Path]) -> None:
    """Create private mount namespace, remount shared_root RO, bind-mount writable_dirs RW."""
    libc = _load_libc()
    libc.unshare.argtypes = [ctypes.c_int]
    libc.unshare.restype = ctypes.c_int
    libc.mount.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_ulong,
        ctypes.c_void_p,
    ]
    libc.mount.restype = ctypes.c_int

    if libc.unshare(CLONE_NEWNS) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"unshare(CLONE_NEWNS) failed: {os.strerror(err)}")

    # Make all mounts private/slave so changes never propagate to host/container namespace
    if libc.mount(None, b"/", None, MS_REC | MS_SLAVE, None) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"mount(/, MS_SLAVE) failed: {os.strerror(err)}")

    # Expose /root/miniconda read-only inside the private mount namespace without
    # modifying host /root (0700) permissions or leaking any other files in /root.
    root_dir = Path("/root")
    conda_dir = Path("/root/miniconda")
    if root_dir.is_dir() and conda_dir.is_dir():
        try:
            root_mode = root_dir.stat().st_mode
        except OSError:
            root_mode = 0o755
        if (root_mode & 0o001) == 0:
            stage = Path(f"/tmp/.p800_conda_stage_{os.getpid()}")
            stage.mkdir(mode=0o700, exist_ok=True)
            b_conda = os.fsencode(str(conda_dir))
            b_stage = os.fsencode(str(stage))
            b_root = os.fsencode(str(root_dir))
            if libc.mount(b_conda, b_stage, None, MS_BIND | MS_REC, None) != 0:
                err = ctypes.get_errno()
                raise OSError(err, f"bind mount {conda_dir} failed: {os.strerror(err)}")
            if (
                libc.mount(
                    b"tmpfs", b_root, b"tmpfs", MS_NOSUID | MS_NODEV, b"mode=0711,size=1m"
                )
                != 0
            ):
                err = ctypes.get_errno()
                raise OSError(err, f"mount tmpfs on /root failed: {os.strerror(err)}")
            os.mkdir(str(conda_dir), 0o755)
            if libc.mount(b_stage, b_conda, None, MS_BIND | MS_REC, None) != 0:
                err = ctypes.get_errno()
                raise OSError(err, f"rebind {conda_dir} failed: {os.strerror(err)}")
            libc.mount(None, b_conda, None, MS_REMOUNT | MS_BIND | MS_RDONLY, None)
            libc.umount2.argtypes = [ctypes.c_char_p, ctypes.c_int]
            libc.umount2.restype = ctypes.c_int
            libc.umount2(b_stage, MNT_DETACH)
            try:
                stage.rmdir()
            except OSError:
                pass

    shared = real_path(policy.shared_root)
    if shared.exists():
        b_shared = os.fsencode(str(shared))
        if libc.mount(b_shared, b_shared, None, MS_BIND | MS_REC, None) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"bind mount {shared} failed: {os.strerror(err)}")
        if (
            libc.mount(None, b_shared, None, MS_REMOUNT | MS_BIND | MS_RDONLY, None)
            != 0
        ):
            err = ctypes.get_errno()
            raise OSError(err, f"remount RO {shared} failed: {os.strerror(err)}")

    # Bind-mount each explicitly approved writable directory as RW
    for wdir in writable_dirs:
        bw = os.fsencode(str(wdir))
        if libc.mount(bw, bw, None, MS_BIND, None) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"bind mount writable {wdir} failed: {os.strerror(err)}")
        if libc.mount(None, bw, None, MS_REMOUNT | MS_BIND, None) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"remount RW {wdir} failed: {os.strerror(err)}")

    # Belt-and-suspenders: explicitly ensure protected paths remain RO even if nested
    for prot in policy.protected_paths:
        p = real_path(prot)
        if p.exists():
            bp = os.fsencode(str(p))
            if libc.mount(bp, bp, None, MS_BIND | MS_REC, None) == 0:
                libc.mount(None, bp, None, MS_REMOUNT | MS_BIND | MS_RDONLY, None)


def _drop_privileges(run_uid: int, run_gid: int, allow_root: bool) -> None:
    """Irreversibly drop supplementary groups, GID, UID, and set NO_NEW_PRIVS."""
    if not allow_root and run_uid == 0:
        raise PermissionError("Refusing to execute job payload as root (UID 0)")

    cur_euid = os.geteuid()
    if cur_euid == 0:
        os.setgroups([])
        if hasattr(os, "setresgid"):
            os.setresgid(run_gid, run_gid, run_gid)
        else:
            os.setgid(run_gid)
        if hasattr(os, "setresuid"):
            os.setresuid(run_uid, run_uid, run_uid)
        else:
            os.setuid(run_uid)
    else:
        # Already non-root: must already match target UID/GID, never silently mismatch
        if cur_euid != run_uid or os.getegid() != run_gid:
            raise PermissionError(
                f"Cannot drop privileges from UID {cur_euid}:{os.getegid()} "
                f"to {run_uid}:{run_gid} without root"
            )

    # Set PR_SET_NO_NEW_PRIVS on Linux so setuid binaries cannot re-escalate
    if sys.platform == "linux":
        libc = _load_libc()
        libc.prctl.argtypes = [
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
        ]
        libc.prctl.restype = ctypes.c_int
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}")

    # Final hard verification — never allow silent fallback to root
    if not allow_root and (os.getuid() == 0 or os.geteuid() == 0):
        raise PermissionError("Privilege drop verification failed: still UID 0")
    if os.getuid() != run_uid or os.geteuid() != run_uid:
        raise PermissionError(f"UID mismatch after drop: got {os.getuid()}/{os.geteuid()}")
    if os.getgid() != run_gid or os.getegid() != run_gid:
        raise PermissionError(f"GID mismatch after drop: got {os.getgid()}/{os.getegid()}")


def make_preexec_fn(policy: SandboxPolicy, writable_dirs: Sequence[Path]):
    """Build a preexec_fn for subprocess.Popen that applies OS isolation and drops privs."""
    wdirs = tuple(writable_dirs)

    def _preexec():
        os.setsid()
        if sys.platform == "linux" and policy.isolation_mode == "strict":
            _apply_mount_isolation(policy, wdirs)
        elif policy.isolation_mode not in ("strict", "user-only"):
            raise SecurityPolicyError(f"Unknown isolation mode: {policy.isolation_mode}")
        _drop_privileges(policy.run_uid, policy.run_gid, policy.allow_root)

    return _preexec


def prepare_output_dir(output_dir: Path, policy: SandboxPolicy) -> None:
    """Create approved output_dir (and .tmp/.cache) owned by run_uid:run_gid."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in (".tmp", ".cache"):
        (output_dir / sub).mkdir(exist_ok=True)
    if os.geteuid() == 0 and policy.run_uid != 0:
        for target in (output_dir, output_dir / ".tmp", output_dir / ".cache"):
            try:
                os.chown(target, policy.run_uid, policy.run_gid)
            except OSError:
                pass


def current_identity() -> dict:
    uid = os.getuid()
    gid = os.getgid()
    try:
        user = pwd.getpwuid(uid).pw_name
    except KeyError:
        user = str(uid)
    return {
        "uid": uid,
        "euid": os.geteuid(),
        "gid": gid,
        "user": user,
    }


def write_audit_event(audit_dir: Path, event: str, payload: dict) -> None:
    """Append a structured JSONL security audit record."""
    try:
        audit_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": now_bj(),
            "event": event,
            "actor": current_identity(),
            **payload,
        }
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        fd = os.open(
            str(audit_dir / "audit.jsonl"),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o644,
        )
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        # Never crash supervisor on transient audit I/O error
        pass


def preflight_check(policy: SandboxPolicy, probe_output_dir: Optional[Path] = None) -> dict:
    """Non-destructive read-only probe of privilege drop, mount namespace, Python & GPU access."""
    report = {
        "ts": now_bj(),
        "host_identity": current_identity(),
        "policy": policy.to_dict(),
        "checks": {},
        "ok": True,
    }
    probe_code = (
        "import json, os, sys\n"
        "res = {'uid': os.getuid(), 'euid': os.geteuid(), 'gid': os.getgid(), "
        "'groups': os.getgroups(), 'python': sys.executable}\n"
        "try:\n"
        "    import torch\n"
        "    res['torch'] = torch.__version__\n"
        "    res['cuda_available'] = bool(torch.cuda.is_available())\n"
        "    res['device_count'] = int(torch.cuda.device_count()) if res['cuda_available'] else 0\n"
        "except Exception as e:\n"
        "    res['torch_error'] = str(e)\n"
        "print(json.dumps(res))\n"
    )
    wdirs = (probe_output_dir,) if probe_output_dir else ()
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_code],
            preexec_fn=make_preexec_fn(policy, wdirs),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            report["ok"] = False
            report["checks"]["sandbox_exec"] = {
                "ok": False,
                "rc": proc.returncode,
                "stderr": proc.stderr.strip(),
            }
        else:
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            report["checks"]["sandbox_exec"] = {"ok": True, **parsed}
            if parsed.get("uid") != policy.run_uid or parsed.get("euid") != policy.run_uid:
                report["ok"] = False
    except Exception as exc:
        report["ok"] = False
        report["checks"]["sandbox_exec"] = {"ok": False, "error": str(exc)}

    return report
