"""Local JSON CLI for persistent HapticGPT Agent sessions."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import sleep
from uuid import uuid4

from hapticgpt_studio.runtime import GenerationRuntime

from .agent import DesignAgent, TERMINAL
from .providers import make_provider
from .schemas import Budget


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("--agent-config", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("new")
    for command in ("show", "send", "undo", "redo", "save", "export", "select", "rerun", "signal"):
        arg = commands.add_parser(command)
        arg.add_argument("session")
        if command == "send":
            arg.add_argument("message")
            attachment = arg.add_mutually_exclusive_group()
            attachment.add_argument("--audio", type=Path)
            attachment.add_argument("--waveform", type=Path)
            attachment.add_argument("--attachment")
        if command in {"select", "rerun"}:
            arg.add_argument("turn")
        if command in {"select", "signal"}:
            arg.add_argument("signal")
        if command == "save":
            arg.add_argument("name")
    return parser.parse_args()


def wait(agent, session, turn):
    while True:
        try:
            row = agent.get_agent_result(session, turn)
            if row["status"] in TERMINAL:
                return row
            sleep(.06)
        except KeyboardInterrupt:
            agent.cancel_agent_task(session, turn)


def dispatch(agent, args):
    command = args.command
    if command == "new":
        return {"session_id": agent.create_session()}
    session = args.session
    if command == "show":
        return agent.get_session(session)
    if command == "select":
        return agent.select_candidate(session, args.turn, args.signal)
    if command == "signal":
        return agent.get_signal(session, args.signal, samples=True)
    if command == "send":
        attachment = (agent.register_audio(session, args.audio) if args.audio else
                      agent.register_waveform(session, args.waveform) if args.waveform else args.attachment)
        task = agent.submit_message(session, args.message, attachment_id=attachment)
    elif command == "rerun":
        task = agent.rerun(session, args.turn)
    elif command == "save":
        task = agent.save_current_asset(session, args.name)
    else:
        call = {"undo": agent.undo, "redo": agent.redo, "export": agent.export_current_signal}[command]
        task = call(session)
    result = wait(agent, session, task)
    if command == "export":
        for call in result["tool_calls"]:
            if call["tool"] == "export_asset" and call["status"] == "ok":
                result["host_export_path"] = str(agent.get_export(session, call["result"]["artifact_id"]))
    return result


def main():
    args = arguments()
    try:
        settings = json.loads(args.agent_config.read_bytes()) if args.agent_config else {}
        if set(settings) - {"provider", "generation", "budget"}:
            raise ValueError("unknown Agent configuration field")
        provider_spec = settings.get("provider", {"type": "rule"})
        kind = provider_spec.get("type")
        fields = {"type", "model", "endpoint", "api", "profile", "effort"} if kind == "openai" else {"type"}
        if set(provider_spec) - fields:
            raise ValueError("Unknown setting for this planner provider.")
        provider = make_provider(kind, **{key: value for key, value in provider_spec.items() if key != "type"})
        with ExitStack() as stack:
            runtime = stack.enter_context(GenerationRuntime(
                args.runtime_config, args.workspace/"jobs"/uuid4().hex, args.workspace/"cache.sqlite")
            ) if args.runtime_config else None
            agent = stack.enter_context(DesignAgent(args.workspace/"sessions", runtime, provider=provider,
                budget=Budget(**settings.get("budget", {})), generation=settings.get("generation")))
            result = dispatch(agent, args)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
        result = {"status": "failed", "error": {"code": type(exc).__name__, "detail": str(exc)}}
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
    return {"failed": 1, "interrupted": 1, "cancelled": 2}.get(result.get("status"), 0)
