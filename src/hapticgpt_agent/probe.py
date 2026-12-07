"""Bounded protocol checks for an explicitly authorized live OpenAI-compatible endpoint."""

import argparse
from importlib.metadata import version
import json
from time import perf_counter

from hapticgpt_dsp import VERSION, execute_recipe
from hapticgpt_v3.analysis import analyze

from .providers import OpenAIProvider, ProviderUnavailable


def integer_object(name):
    return {"type": "object", "additionalProperties": False, "required": [name],
            "properties": {name: {"type": "integer"}}}


TOOL = {"type": "function", "name": "render_test_tone", "strict": True,
        "description": "Render a fixed local haptic test tone and measure its dominant frequency.",
        "parameters": integer_object("frequency_hz")}
TOOL_PROMPT = ("Call render_test_tone with frequency_hz=90. After receiving its output, return only "
               "a JSON object with the integer property dominant_hz matching the measured output.")


def check(condition, code, detail):
    if not condition:
        raise ProviderUnavailable(detail, code)


def structured(value, field, expected):
    try:
        data = json.loads(value)
    except (ValueError, RecursionError):
        raise ProviderUnavailable("Expected JSON matching the requested schema.", "schema_output") from None
    check(type(data) is dict and set(data) == {field} and type(data[field]) is int and data[field] == expected,
          "schema_output", "Returned JSON did not satisfy the expected schema and value.")


def tool_output(provider, response, *, name=TOOL["name"], field="frequency_hz", expected=90):
    if provider.config.api == "responses":
        shape = getattr(response, "object", None)
        check(shape != "chat.completion", "chat_shape_on_responses", "Responses returned a Chat Completions object.")
        items = getattr(response, "output", None)
        check(shape == "response" and getattr(response, "status", None) == "completed" and isinstance(items, list),
              "response_shape", "Expected completed Responses output items.")
        calls = [item for item in items if getattr(item, "type", None) == "function_call"]
        transcript = [item.model_dump(exclude_none=True) for item in items
                      if getattr(item, "type", None) in {"function_call", "reasoning", "message"}]
    else:
        choices = getattr(response, "choices", None)
        check(getattr(response, "object", None) == "chat.completion" and bool(choices)
              and choices[0].finish_reason == "tool_calls", "response_shape", "Expected Chat Completions tool calls.")
        calls = choices[0].message.tool_calls or []
        transcript = [{"role": "assistant", "tool_calls": [item.model_dump(exclude_none=True) for item in calls]}]
    check(len(calls) == 1, "tool_count", "Expected exactly one requested tool call.")
    call = calls[0]
    responses = provider.config.api == "responses"
    function = call if responses else getattr(call, "function", None)
    call_id = getattr(call, "call_id" if responses else "id", None)
    check(isinstance(call_id, str) and 0 < len(call_id) <= 256
          and getattr(function, "name", None) == name,
          "tool_identity", "Received an unsupported function or invalid call ID.")
    args = getattr(function, "arguments", None)
    check(isinstance(args, str) and len(args) <= 256, "tool_arguments", "Received invalid tool arguments.")
    structured(args, field, expected)
    return call_id, transcript


def run_probe(provider, *, total_timeout=45):
    started = perf_counter()
    rows = []
    count = 0
    completed_usage = []
    receipt = {"status": "failed", "provider": provider.identity, "model": provider.model,
               "endpoint": provider.endpoint, "api": provider.config.api, "steps": rows,
               "tool_executions": 0}

    def network(invoke, **arguments):
        nonlocal count
        remaining = total_timeout - (perf_counter() - started)
        check(count < 5 and remaining > 0, "budget", "Probe request or time budget reached.")
        count += 1
        return invoke(timeout=min(12, remaining), **arguments)

    def stage(name, operation, validation, *, usage=True):
        step_started = perf_counter()
        before = count
        row = {"name": name, "status": "failed"}
        row.update(requested_model=provider.model, reasoning_effort=provider.config.effort)
        result = None
        try:
            response = operation()
            if usage:
                row["usage"] = provider.usage(response)
                row["returned_model"] = provider.response_model(response)
                completed_usage.append(row["usage"])
            result = validation(response)
            row["status"] = "passed"
            if usage and row["usage"] is None:
                row.update(status="failed", code="usage_missing_or_invalid",
                           detail="Token usage fields are missing or inconsistent.")
        except ProviderUnavailable as error:
            row.update(code=error.code, detail=str(error), http_status=error.http_status)
        except (AttributeError, KeyError, TypeError, ValueError):
            row.update(code="invalid_response", detail="API returned an unreadable response.")
        row.update(elapsed_s=perf_counter()-step_started, requests=count-before)
        rows.append(row)
        return result

    try:
        with provider.connection() as client:
            receipt["sdk_version"] = version("openai")

            def models(page):
                data = getattr(page, "data", None)
                check(isinstance(data, list), "model_list_shape", "Expected a model list.")
                receipt["listed_models"] = len(data)
                receipt["model_listed"] = any(getattr(item, "id", None) == provider.model for item in data)
                check(receipt["model_listed"], "model_unlisted", "Configured model is absent from the first model page.")

            def complete(**params):
                return network(provider.complete, client=client, **params)

            stage("models", lambda: network(provider.request, operation=client.models.list), models, usage=False)
            stage("plain_text", lambda: complete(prompt="Reply with the single word READY."),
                  provider.response_text)
            plain = rows[-1]
            if plain.get("code") in {"chat_shape_on_responses", "response_shape", "connection", "timeout"} or plain.get(
                    "http_status") in {401, 403, 404, 429}:
                receipt["detail"] = plain["detail"]
            else:
                stage("json_schema", lambda: complete(prompt="Return a JSON object whose answer is the integer 42.",
                                                       schema=("probe_answer", integer_object("answer"))),
                      lambda response: structured(provider.response_text(response), "answer", 42))
                call = stage("function_call", lambda: complete(prompt=TOOL_PROMPT, tools=[TOOL]),
                             lambda response: tool_output(provider, response))
                if call:
                    call_id, transcript = call
                    recipe = {"version": VERSION, "inputs": {}, "steps": [{"id": "tone", "type": "generate_dsp",
                        "parameters": {"kind": "sine", "seconds": .5, "frequency_hz": 90, "amplitude": .25}}]}
                    signal = execute_recipe(recipe).signal
                    dominant = round(analyze(signal.wave)["dominant_hz"])
                    receipt["tool_executions"] = 1
                    receipt["tool_receipt"] = {"canonical_sha256": signal.wave.canonical_sha256,
                                               "dominant_hz": dominant}
                    result = json.dumps({"dominant_hz": dominant})
                    if provider.config.api == "responses":
                        transcript = [{"role": "user", "content": TOOL_PROMPT}, *transcript,
                                      {"type": "function_call_output", "call_id": call_id, "output": result}]
                    else:
                        transcript.append({"role": "tool", "tool_call_id": call_id, "content": result})
                    stage("tool_roundtrip", lambda: complete(prompt=TOOL_PROMPT, tools=[TOOL], continuation=transcript,
                            schema=("probe_measurement", integer_object("dominant_hz"))),
                          lambda response: structured(provider.response_text(response), "dominant_hz", dominant))
    except ProviderUnavailable as error:
        receipt.update(status="unavailable" if error.code in {"key_missing", "unavailable"} else "failed",
                       detail=str(error), code=error.code)
    if len(rows) == 5 and all(row["status"] == "passed" for row in rows):
        receipt["status"] = "completed"
    reported = [usage for usage in completed_usage if usage is not None]
    receipt.update(elapsed_s=perf_counter()-started, requests=count,
                   usage={key: sum(item[key] for item in reported)
                          for key in ("input_tokens", "output_tokens", "total_tokens")} if reported else None,
                   responses_with_usage=len(reported))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Allow up to five authenticated requests that may incur fees.")
    parser.add_argument("--api", choices=("responses", "chat_completions"))
    parser.add_argument("--profile", choices=("fast", "balanced", "advanced", "deep"))
    args = parser.parse_args()
    if not args.live:
        parser.error("Pass --live to authorize authenticated requests.")
    try:
        provider = OpenAIProvider(api=args.api, profile=args.profile)
        if provider.config.api == "responses":
            from .compare import profile_probe
            result = profile_probe(provider)
        else:
            result = run_probe(provider)
    except (OSError, RuntimeError, ValueError) as error:
        result = {"status": "unavailable", "detail": str(error), "requests": 0}
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
