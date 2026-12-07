"""Read-only resource samples used by the runtime and Studio diagnostics."""

import csv
from functools import lru_cache
import os
import platform
import subprocess

import psutil

GIB = 1024**3
CUDA_START_FREE_MIB = 9 * 1024  # Match StudioHapticGen's existing CUDA admission check.


@lru_cache(maxsize=1)
def cpu_name():
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor()


def gpu_memory():
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free,memory.used",
             "--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL, text=True, timeout=2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return [{"index": index.strip(), "uuid": uuid.strip(), "name": name.strip(),
                 "total_mib": int(total), "free_mib": int(free), "used_mib": int(used)}
                for index, uuid, name, total, free, used in csv.reader(rows.splitlines())]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def cuda_free_mib():
    gpus = gpu_memory()
    if not gpus:
        return None
    preferred = os.getenv("CUDA_VISIBLE_DEVICES")
    if preferred is None:
        # nvidia-smi ordering can differ from CUDA's ordering on multiple cards.
        return gpus[0]["free_mib"] if len(gpus) == 1 else None
    identifier = preferred.split(",")[0].strip()
    if not identifier:
        return None
    if identifier.isdigit() and len(gpus) > 1 and os.getenv("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        return None
    return next((gpu["free_mib"] for gpu in gpus if gpu["index"] == identifier
                 or gpu["uuid"].startswith(identifier) and identifier.startswith("GPU-")), None)


def memory():
    info = psutil.virtual_memory()
    return {"total_bytes": info.total, "available_bytes": info.available}
