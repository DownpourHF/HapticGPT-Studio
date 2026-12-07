"""Start or stop the hidden Windows CLI, reusing the Studio server and owner record."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import socket
import sqlite3
import subprocess
import sys
from time import perf_counter, sleep

from .host import REPO
from .lifecycle import (DEFAULT_CONFIG, DEFAULT_PORT, DEFAULT_WORKSPACE, STOP_TIMEOUT,
                        matching_service, owner_at, stop_workspace)

START_TIMEOUT = 45


def check_resources(config):
    if not config.is_file():
        raise RuntimeError("Studio configuration is missing. Restore configs/studio/phase9a.json.")
    dist = REPO / "studio/dist"
    index = dist / "index.html"
    if index.is_file():
        assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', index.read_text(encoding="utf-8"))
        if assets and all((dist / name[1:]).is_file() for name in assets):
            return
    raise RuntimeError("Studio frontend build is incomplete. Run start_studio.ps1 -Build once.")


def start(root, port, report):
    started = perf_counter()
    config = Path(os.getenv("HAPTICGPT_STUDIO_CONFIG", DEFAULT_CONFIG)).resolve()
    check_resources(config)
    report("Studio Python, runtime configuration and built frontend available.")
    owner, process = owner_at(root)
    if process:
        health = matching_service(root, owner, process)
        if health:
            report(f"Reused PID {process.pid}, port {owner['port']}, run {owner['run_id']} "
                   f"in {perf_counter()-started:.2f}s.")
            return owner["port"]
        raise RuntimeError("The workspace owner is running but could not be verified. "
                           "Wait for it to finish or close its original host normally.")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(.5)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is in use by a different service or workspace. "
                               "Use another port or close that application normally.")

    command = [sys.executable, "-m", "hapticgpt_web", "--background", "--port", str(port),
               "--workspace", str(root), "--config", str(config)]
    # Raw stderr can contain private settings in dependency tracebacks. Record trusted diagnostics only.
    child = subprocess.Popen(command, cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    report(f"Started hidden backend launcher PID {child.pid} on port {port}; startup preload disabled.")
    while perf_counter()-started < START_TIMEOUT:
        if child.poll() is not None:
            raise RuntimeError(f"Studio backend exited during startup (code {child.returncode}). "
                               "Check the workspace, port and Studio dependencies.")
        owner, process = owner_at(root)
        if process and owner["port"] == port:
            health = matching_service(root, owner, process)
            if health:
                report(f"Ready in {perf_counter()-started:.2f}s, host initialization {health['startup_s']:.2f}s; "
                       f"PID {process.pid}, port {port}, run {owner['run_id']}.")
                return port
        sleep(.15)
    raise RuntimeError(f"Studio did not report readiness within {START_TIMEOUT}s. "
                       "Retry Launch or use Stop after the backend becomes reachable.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop"))
    parser.add_argument("--workspace", default=os.getenv("HAPTICGPT_STUDIO_WORKSPACE", DEFAULT_WORKSPACE))
    parser.add_argument("--port", type=int, default=os.getenv("HAPTICGPT_STUDIO_PORT", DEFAULT_PORT))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    root = Path(args.workspace).resolve()
    log = root / "launcher.log"

    def report(message):
        with log.open("a", encoding="utf-8") as stream:
            print(datetime.now().astimezone().isoformat(timespec="seconds"), message, file=stream)
        print(message)

    try:
        root.mkdir(parents=True, exist_ok=True)
        report(f"Requested {args.action}; log {log}.")
        # Independent of the Agent database lock. Windows releases this SQLite lock on process exit.
        lease = sqlite3.connect(root / "launcher-lock.sqlite", timeout=STOP_TIMEOUT+START_TIMEOUT)
        try:
            lease.execute("BEGIN EXCLUSIVE")
            if args.action == "stop":
                stop_workspace(root, report)
            else:
                port = start(root, args.port, report)
        finally:
            lease.close()
        if args.action == "start" and not args.no_browser:
            address = f"http://127.0.0.1:{port}/"
            os.startfile(address)
            report(f"Dispatched {address} to the default browser.")
    except (RuntimeError, OSError, ValueError, sqlite3.Error) as exc:
        detail = str(exc) if type(exc) is RuntimeError else f"{type(exc).__name__} during launcher operation."
        try:
            report(f"Failed: {detail}")
        except OSError:
            print(detail)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
