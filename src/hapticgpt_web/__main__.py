"""Launch one Uvicorn process and one workspace owner."""

import argparse
import os
from pathlib import Path
import socket
from threading import Thread
from time import sleep
import webbrowser

import uvicorn
from starlette.concurrency import run_in_threadpool

from .app import from_environment
from .lifecycle import DEFAULT_PORT, DEFAULT_WORKSPACE, matching_service, owner_at, stop_workspace


class LocalServer(uvicorn.Server):
    async def on_tick(self, counter):
        studio = getattr(self.config.app.state, "studio", None)
        if studio is not None and (studio.root / f"stop-{studio.run_id}.json").is_file():
            self.config.app.state.stopping = True
            stopped = await run_in_threadpool(studio.device.stop)
            studio.shutdown_device_stop = {key: stopped[key] for key in
                ("status", "playback_id", "position_s", "duration_s", "simulated") if key in stopped}
            return True
        return await super().on_tick(counter)


def open_when_ready(root, port, showcase=False):
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        owner, process = owner_at(root)
        if process and owner["port"] == port and matching_service(root, owner, process):
            webbrowser.open(base + ('/?showcase=1' if showcase else ''))
            return
        sleep(.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--workspace")
    parser.add_argument("--config")
    parser.add_argument("--demos")
    parser.add_argument("--dev-port", type=int)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--showcase", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--background", action="store_true", help="Skip startup preload and access logging")
    args = parser.parse_args()
    os.environ["HAPTICGPT_STUDIO_PORT"] = str(args.port)
    for key, value in (("WORKSPACE", args.workspace), ("CONFIG", args.config), ("DEMOS", args.demos),
                       ("DEV_PORT", args.dev_port)):
        if value is not None:
            os.environ["HAPTICGPT_STUDIO_" + key] = str(value)
    root = Path(os.getenv("HAPTICGPT_STUDIO_WORKSPACE", DEFAULT_WORKSPACE)).resolve()
    if args.stop:
        stop_workspace(root)
        return
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    # Claim the loopback port before starting the workspace lifespan or opening a browser.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", args.port))
        listener.listen()
        if args.open:
            Thread(target=open_when_ready, args=(root, args.port, args.showcase), daemon=True).start()
        config = uvicorn.Config(from_environment(startup_preload=not args.background), host="127.0.0.1",
                                port=args.port, workers=1, proxy_headers=False, timeout_graceful_shutdown=185,
                                access_log=not args.background)
        server = LocalServer(config)
        server.run(sockets=[listener])
        if not server.started:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
