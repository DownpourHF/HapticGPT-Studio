"""Single-owner transport for a model process and a bounded request at a time."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter, sleep, time
from uuid import uuid4

from .worker import publish


class WorkerError(RuntimeError):
    def __init__(self, stage, detail):
        super().__init__(detail)
        self.stage = stage


@dataclass(frozen=True)
class WorkerSpec:
    executable: Path
    settings: dict
    module: str = "hapticgpt_studio.worker"


class ProcessWorker:
    def __init__(self, root, spec):
        self.root, self.spec = Path(root), spec
        self.process = None
        self.ready = None
        self.directory = None
        self.starts = 0
        self.busy = False
        self.last_activity = None

    @property
    def status(self):
        running = self.process is not None and self.process.poll() is None
        return {"state": ("busy" if self.busy else "idle" if self.ready else "loading") if running else "stopped",
                "starts": self.starts, "ready": self.ready if running else None,
                "idle_s": max(0, perf_counter()-self.last_activity) if running and self.last_activity is not None else None}

    def _wait(self, target, deadline, stage, progress=None):
        stage_file = target.with_suffix(".stage")
        last = None
        while True:
            if perf_counter() >= deadline:
                raise WorkerError("timeout", f"worker timed out during {stage}")
            if progress and stage_file.exists():
                current = json.loads(stage_file.read_bytes())["stage"]
                if current != last:
                    progress(current)
                    last = current
            if target.exists():
                return json.loads(target.read_bytes())
            error = self.directory / "startup-error.json"
            if error.exists():
                detail = json.loads(error.read_bytes())
                raise WorkerError(detail["stage"], detail["error"])
            if self.process.poll() is not None:
                raise WorkerError(stage, f"worker exited with {self.process.returncode}; see worker.log")
            sleep(.025)

    def start(self, deadline):
        if self.ready and self.process.poll() is None:
            self.last_activity = perf_counter()
            return self.ready
        self.stop()
        self.directory = self.root / uuid4().hex
        self.directory.mkdir(parents=True)
        publish(self.directory / "settings.json", {**self.spec.settings, "launch_time": time()})
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                   PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        env.pop("OPENAI_API_KEY", None)
        # The host owns shutdown, including when its Windows console is interrupted.
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            with (self.directory / "worker.log").open("wb") as stream:
                self.process = subprocess.Popen([str(self.spec.executable), "-u", "-m", self.spec.module,
                                                 str(self.directory)], stdin=subprocess.PIPE, stdout=stream,
                                                 stderr=subprocess.STDOUT, env=env, creationflags=creationflags)
            self.starts += 1
            self.ready = self._wait(self.directory / "ready.json", deadline, "load")
            self.last_activity = perf_counter()
            return self.ready
        except (WorkerError, OSError, ValueError):
            self.stop(force=True)
            raise

    def request(self, deadline, progress=None, **command):
        self.start(deadline)
        token = uuid4().hex
        request = {"action": "run", "token": token, **command}
        self.busy = True
        try:
            self.process.stdin.write((json.dumps(request, allow_nan=False) + "\n").encode())
            self.process.stdin.flush()
            return self._wait(self.directory / (token + ".json"), deadline, "request", progress)
        except (OSError, ValueError, WorkerError):
            self.stop(force=True)
            raise
        finally:
            self.busy = False
            self.last_activity = perf_counter()

    def stop(self, *, force=False):
        process = self.process
        self.ready = None
        if process is None:
            return
        try:
            if process.poll() is None:
                if not force:
                    try:
                        process.stdin.write(b'{"action":"shutdown"}\n')
                        process.stdin.flush()
                        process.wait(timeout=2)
                    except (OSError, subprocess.TimeoutExpired):
                        force = True
                if force and process.poll() is None:
                    if os.name == "nt":
                        # Windows venv executables may be redirectors. Kill the owned
                        # process tree on a hard failure, including the actual Python.
                        try:
                            subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                           timeout=5, creationflags=subprocess.CREATE_NO_WINDOW, check=True)
                        except (OSError, subprocess.SubprocessError):
                            if process.poll() is None:
                                process.kill()
                    else:
                        process.kill()
                    process.wait(timeout=5)
        finally:
            process.stdin.close()
            self.process = None
