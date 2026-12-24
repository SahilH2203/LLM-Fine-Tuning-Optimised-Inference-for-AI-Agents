import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import random
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from src.config import ROOT

PACKAGES = (
    "pip",
    "torch",
    "transformers",
    "peft",
    "trl",
    "bitsandbytes",
    "accelerate",
    "datasets",
    "huggingface-hub",
    "vllm",
    "PyYAML",
    "pytest",
    "ruff",
)


class Pending(RuntimeError):
    """An execution prerequisite is unavailable."""


def timestamp():
    return datetime.now(UTC).isoformat()


def run_id(stage):
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{stage}-{uuid4().hex[:10]}"


def seed_everything(seed, torch=None):
    random.seed(seed)
    if torch is not None:
        from transformers import set_seed

        set_seed(seed)


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def event(directory, kind, **values):
    with (directory / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(canonical({"timestamp": timestamp(), "event": kind, **values}) + "\n")


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def artifact_checksums(directory):
    return {
        path.relative_to(directory).as_posix(): checksum(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not path.is_symlink() and path.name != "manifest.json"
    }


def command(args, cwd=None):
    try:
        return subprocess.run(
            args,
            cwd=cwd,
            check=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_state(root=ROOT):
    commit = command(["git", "rev-parse", "--verify", "HEAD"], root)
    status = command(["git", "status", "--porcelain=v1", "--untracked-files=all"], root)
    return {
        "commit": commit,
        "branch": command(["git", "symbolic-ref", "--short", "HEAD"], root),
        "dirty": None if status is None else bool(status),
        "status": None if status is None else status.splitlines(),
    }


def _cpu_and_ram():
    if platform.system() == "Windows":
        import ctypes
        import winreg

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                ("total_phys", ctypes.c_uint64),
                ("available_phys", ctypes.c_uint64),
                ("total_page_file", ctypes.c_uint64),
                ("available_page_file", ctypes.c_uint64),
                ("total_virtual", ctypes.c_uint64),
                ("available_virtual", ctypes.c_uint64),
                ("available_extended_virtual", ctypes.c_uint64),
            ]

        state = MemoryStatus()
        state.length = ctypes.sizeof(state)
        ram = (
            state.total_phys
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state))
            else None
        )
        processor = platform.machine()
        try:
            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        return {"cpu": [processor], "ram_bytes": ram}
    cpu = platform.processor() or platform.machine()
    ram = None
    if platform.system() == "Linux":
        try:
            cpu = next(
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            )
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (OSError, StopIteration, ValueError):
            pass
    return {"cpu": [cpu], "ram_bytes": ram}


def inventory(path):
    query = "index,name,memory.total,compute_cap,driver_version"
    result = command(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    gpus = []
    if result:
        for line in result.splitlines():
            index, name, memory, compute, driver = (value.strip() for value in line.split(","))
            gpus.append(
                dict(
                    index=int(index),
                    name=name,
                    vram_mib=int(memory),
                    compute_capability=compute,
                    driver=driver,
                )
            )
    smi = command(["nvidia-smi"])
    cuda_match = re.search(r"CUDA (?:UMD )?Version:\s*([^|\s]+)", smi or "")
    cuda_driver = cuda_match[1] if cuda_match else None
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        **_cpu_and_ram(),
        "physical_gpu_count": len(gpus) if result is not None else None,
        "gpus": gpus,
        "nvidia_smi_available": smi is not None,
        "cuda_driver_max": cuda_driver,
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "cuda_toolkit": command(["nvcc", "--version"]),
        "disk_free_bytes": shutil.disk_usage(path).free,
        "disk_path": str(path),
        "packages": packages,
    }
