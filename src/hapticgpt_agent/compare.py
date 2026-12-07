"""Compare explicit Studio profiles on the same bounded haptic task."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from hapticgpt_dsp import VERSION, execute_recipe
from hapticgpt_studio.worker import publish
from hapticgpt_v3.analysis import analyze

from .agent import DesignAgent, TERMINAL
from .probe import TOOL, check, integer_object, structured, tool_output
from .provider_config import PROFILES, provider_config
from .providers import OpenAIProvider, ProviderUnavailable

MEASURE = {"type": "function", "name": "measure_test_tone", "strict": True,
           "description": "Measure the dominant frequency of a tone in the returned local signal slot.",
           "parameters": integer_object("signal_slot")}
TASK = ("Render a 90 Hz haptic tone. Call render_test_tone with frequency_hz=90. Next call measure_test_tone "
        "with the signal_slot returned by the renderer. After the measurement return only "
        "a JSON object with integer dominant_hz taken from the measurement.")
AGENT_TASK = "Create a two second DSP sine tone at 90 Hz with peak below 0.5."


def tone():
    recipe = {"version": VERSION, "inputs": {}, "steps": [{"id": "tone", "type": "generate_dsp",
        "parameters": {"kind": "sine", "seconds": .5, "frequency_hz": 90, "amplitude": .25}}]}
    return execute_recipe(recipe).signal


def profile_probe(provider, *, list_models=True, total_timeout=75):
    """Exercise two separate DSP tools and a JSON Schema result on the Responses wire."""
    started = perf_counter()
    rows = []
    results = {}
    end = started + total_timeout
    calls = 0

    def stage(name, request, validate, *, count_usage=True):
        nonlocal calls
        began = perf_counter()
        response = error = None
        attempted = False
        try:
            check(perf_counter() < end, "budget", "Profile time budget reached.")
            calls += 1
            attempted = True
            response = request(min(32, max(.01, end-perf_counter())))
            return validate(response)
        except ProviderUnavailable as exc:
            error = exc
            raise
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError) as exc:
            error = ProviderUnavailable("API returned an unreadable response.", "invalid_response")
            raise error from None
        finally:
            metric = provider.metrics(elapsed=perf_counter()-began, response=response, error=error,
                                      attempted=attempted)
            metric.update(name=name, requests=int(attempted), detail=str(error) if error else None)
            if metric["status"] == "completed":
                metric["status"] = "passed"
                if count_usage and metric["usage"] is None:
                    metric.update(status="failed", error_code="usage_missing_or_invalid",
                                  detail="Token usage fields are missing or inconsistent.")
            rows.append(metric)

    try:
        with provider.connection() as client:
            if list_models:
                page = stage("models", lambda timeout: provider.request(client.models.list, timeout=timeout),
                             lambda response: model_ids(response), count_usage=False)
                results["model_listed"] = provider.model in page
                results["listed_models"] = len(page)
            check(provider.config.api == "responses", "protocol",
                  "The two-round profile benchmark requires the Responses protocol.")
            tools = [TOOL, MEASURE]
            history = [{"role": "user", "content": TASK}]
            reasoning_items = encrypted_items = 0
            ids = set()

            def record(reply, tool, field, value):
                nonlocal reasoning_items, encrypted_items
                call_id, output = tool_output(provider, reply, name=tool["name"], field=field, expected=value)
                check(call_id not in ids, "duplicate_call_id", "The second tool reused the first call ID.")
                ids.add(call_id)
                reasoning_items += sum(item["type"] == "reasoning" for item in output)
                encrypted_items += sum(item["type"] == "reasoning" and bool(item.get("encrypted_content"))
                                       for item in output)
                history.extend(output)
                return call_id

            def request(timeout, *, choice=None, format=None):
                return provider.complete(client, prompt=TASK, continuation=history, next_tool=choice,
                                         tools=tools, schema=format, limit=2304, timeout=timeout)

            first_id = stage("render_tool_call", lambda timeout: request(timeout, choice=TOOL["name"]),
                             lambda reply: record(reply, TOOL, "frequency_hz", 90))
            signal = tone()
            slot = 7
            history.append({"type": "function_call_output", "call_id": first_id,
                            "output": json.dumps({"signal_slot": slot})})
            results["tool_executions"] = 1
            second_id = stage("measure_tool_call", lambda timeout: request(timeout, choice=MEASURE["name"]),
                              lambda reply: record(reply, MEASURE, "signal_slot", slot))
            dominant = round(analyze(signal.wave)["dominant_hz"])
            history.append({"type": "function_call_output", "call_id": second_id,
                            "output": json.dumps({"dominant_hz": dominant})})
            results.update(tool_executions=2, distinct_call_ids=len(ids), reasoning_items_forwarded=reasoning_items,
                           encrypted_reasoning_items_forwarded=encrypted_items, dominant_hz=dominant,
                           canonical_sha256=signal.wave.canonical_sha256)
            stage("structured_result", lambda timeout: request(timeout, format=("measurement", integer_object("dominant_hz"))),
                  lambda reply: structured(provider.response_text(reply), "dominant_hz", dominant))
    except ProviderUnavailable as error:
        results.update(detail=str(error), code=error.code)
    complete = len(rows) == (4 if list_models else 3) and all(row["status"] == "passed" for row in rows)
    reported = [row["usage"] for row in rows if row["usage"] is not None]
    usage_fields = {key for item in reported for key in item}
    return {**results, "status": "completed" if complete else "failed" if calls else "unavailable",
            "provider": provider.identity, "profile": provider.config.profile, "model": provider.model,
            "reasoning_effort": provider.config.effort, "endpoint": provider.endpoint,
            "api": provider.config.api, "steps": rows, "requests": calls, "elapsed_s": perf_counter()-started,
            "usage": {key: sum(item.get(key, 0) for item in reported) for key in sorted(usage_fields)} if reported else None}


def model_ids(page):
    data = getattr(page, "data", None)
    check(isinstance(data, list), "model_list_shape", "Expected a model list.")
    return {item.id for item in data if isinstance(getattr(item, "id", None), str)}


def agent_check(provider, workspace):
    with DesignAgent(workspace, provider=provider) as agent:
        session = agent.create_session()
        turn = agent.submit_message(session, AGENT_TASK)
        while (row := agent.get_agent_result(session, turn))["status"] not in TERMINAL:
            sleep(.06)
    chosen = next((item for item in row.get("candidates", []) if item["signal_id"] == row.get("selected_signal")), {})
    return {"status": row["status"], "design_status": row.get("design_status"), "planner_source": row.get("planner_source"),
            "elapsed_s": row.get("elapsed_s"), "request": row.get("provider") or row.get("online_attempt"),
            "error": row.get("error"), "tools": [item["tool"] for item in row.get("tool_calls", [])],
            "canonical_sha256": chosen.get("canonical_sha256"), "dominant_hz": chosen.get("properties", {}).get("dominant_hz")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Authorize up to 17 authenticated requests.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="append", choices=tuple(PROFILES), help="Limit the explicit comparison.")
    args = parser.parse_args()
    if not args.live:
        parser.error("Pass --live to authorize authenticated requests.")
    base = provider_config(profile="balanced", api="responses")
    provider = OpenAIProvider(config=base)
    started = perf_counter()
    report = {"endpoint": base.endpoint, "model_list": {}, "task": TASK, "agent_task": AGENT_TASK, "profiles": []}
    with provider.connection() as client:
        ids = model_ids(provider.request(client.models.list, timeout=15))
    report["model_list"] = {"status": "passed", "requests": 1, "elapsed_s": perf_counter()-started,
                            "count": len(ids), "matches": {model: model in ids for model, _ in PROFILES.values()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        for profile, (model, effort) in PROFILES.items():
            if args.profile and profile not in args.profile:
                continue
            selected = OpenAIProvider(config=replace(base, profile=profile, model=model, effort=effort))
            result = profile_probe(selected, list_models=False)
            if result["status"] == "completed":
                result["agent"] = agent_check(selected, Path(tmp) / profile)
            report["profiles"].append(result)
            publish(args.output, report)
            print(json.dumps({"profile": profile, "protocol": result["status"], "usage": result["usage"],
                              "agent": result.get("agent", {}).get("status")}), flush=True)
    return int(not all(row["status"] == "completed" and row.get("agent", {}).get("status") == "completed"
                       and row["agent"]["design_status"] == "pass" for row in report["profiles"]))


if __name__ == "__main__":
    raise SystemExit(main())
