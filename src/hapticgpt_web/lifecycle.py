"""Identity and graceful stop for the local Studio CLI and Windows launcher."""

from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import psutil

from hapticgpt_agent.session import identifier

from .host import REPO, read

SERVICE = "hapticgpt-studio"
DEFAULT_WORKSPACE = REPO / "runs/studio"
DEFAULT_CONFIG = REPO / "configs/studio/phase9a.json"
DEFAULT_PORT = 8765
STOP_TIMEOUT = 210


def path_id(path):
    return sha256(os.fsencode(os.path.normcase(Path(path).resolve()))).hexdigest()


def workspace_identity(root):
    return {"service": SERVICE, "workspace_id": path_id(root), "checkout_id": path_id(REPO)}


def health_at(port, timeout=1):
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        if response.status == 200:
            result = json.loads(response.read(4096))
            if isinstance(result, dict):
                return result
    except (OSError, HTTPException, ValueError):
        return None
    finally:
        connection.close()


def owner_at(root):
    try:
        owner = read(root / "host-owner.json")
        if owner is None:
            return None, None
        identifier(owner["run_id"])
        if type(owner["port"]) is not int or not 1 <= owner["port"] <= 65535:
            raise ValueError
        if type(owner["pid"]) is not int or owner["pid"] <= 0:
            raise ValueError
        process = psutil.Process(owner["pid"])
        if "started_at" in owner and process.create_time() != owner["started_at"]:
            return owner, None
        return owner, process
    except psutil.NoSuchProcess:
        return owner, None
    except (ValueError, KeyError, TypeError, AttributeError, psutil.AccessDenied) as exc:
        raise RuntimeError("The workspace owner record is invalid or inaccessible. Check host-owner.json.") from exc


def matching_service(root, owner, process):
    health = health_at(owner["port"])
    if not health or not process.is_running() or health.get("status") != "ok":
        return None
    identity = workspace_identity(root)
    if (all(health.get(key) == value and owner.get(key) == value for key, value in identity.items())
            and all(health.get(key) == owner[key] for key in ("run_id", "pid"))):
        return health
    return None


def stop_workspace(root, report=print):
    owner, process = owner_at(root)
    if process is None:
        report("Studio is already stopped.")
        return
    health = matching_service(root, owner, process)
    if not health:
        # Older console hosts have the workspace-scoped owner/run ID but no health fingerprint.
        legacy = health_at(owner["port"]) if "service" not in owner else None
        if not legacy or legacy.get("run_id") != owner["run_id"] or legacy.get("phase") != "10B-1":
            raise RuntimeError("No matching Studio server for this workspace. Close its original host normally.")

    run = owner["run_id"]
    marker = root / f"stop-{run}.json"
    marker.touch(exist_ok=True)
    report(f"Graceful stop requested for PID {process.pid}, port {owner['port']}, run {run}.")
    started = perf_counter()
    while marker.is_file() and process.is_running() and perf_counter() - started < STOP_TIMEOUT:
        sleep(.1)
    try:
        process.wait(timeout=max(.1, STOP_TIMEOUT-(perf_counter()-started)))
    except psutil.TimeoutExpired as exc:
        raise RuntimeError("Studio is still closing. Leave it to finish and retry Stop. No process was force-killed.") from exc
    audit = read(root / "last-shutdown.json", {})
    if (marker.is_file() or audit.get("run_id") != run or not audit.get("all_workers_exited")):
        raise RuntimeError("The Studio process exited but its shutdown receipt did not confirm worker cleanup.")
    report(f"Studio PID {process.pid} exited in {perf_counter()-started:.2f}s. Workers exited: "
           + json.dumps(audit.get("workers", []), separators=(",", ":")))
