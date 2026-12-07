"""Read-only environment inventory; never opens a camera or installs packages."""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def inspect() -> dict:
    root = Path(__file__).resolve().parents[1]
    disk = shutil.disk_usage(root)
    packages = {}
    for name in ("numpy", "opencv-python", "opencv-contrib-python", "mediapipe",
                 "PySide6", "torch", "pandas", "scikit-learn", "psutil"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {
        "platform": platform.platform(), "python": sys.version,
        "python_executable": sys.executable, "processor": platform.processor(),
        "logical_cores": os.cpu_count(), "disk_free_gib": round(disk.free / 2**30, 2),
        "packages": packages, "camera_tested": False,
    }
    try:
        import psutil
        result["ram_gib"] = round(psutil.virtual_memory().total / 2**30, 2)
    except ImportError:
        result["ram_gib"] = None
    gpu_command = shutil.which("nvidia-smi")
    if gpu_command:
        run = subprocess.run(
            [gpu_command, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        )
        result["nvidia_smi"] = {"returncode": run.returncode,
                                "output": run.stdout.strip(), "error": run.stderr.strip()}
    else:
        result["nvidia_smi"] = None
    try:
        import torch
        result["torch_runtime"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                                   "cuda_available": torch.cuda.is_available()}
    except ImportError:
        result["torch_runtime"] = None
    except (OSError, RuntimeError) as exc:
        result["torch_runtime"] = {"error": str(exc)}
    return result


if __name__ == "__main__":
    print(json.dumps(inspect(), ensure_ascii=True, indent=2))
