"""Scoped Studio execution, model-job following, and independent candidate evaluation."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter, sleep

from hapticgpt_dsp import VERSION, Signal
from hapticgpt_studio.cache import file_sha
from hapticgpt_studio.runtime import TERMINAL

from .policy import DSP, GENERATION
from .schemas import bounded_json


class StopTask(RuntimeError):
    pass


class ToolFailure(RuntimeError):
    def __init__(self, tool, error):
        super().__init__(error.get("detail", error.get("reason", str(error))))
        self.stage = tool


def selection_key(item):
    checks = item["constraints"]["checks"]
    hard = item["constraints"]["hard_constraints"]
    severity = {"pass": 2, "unknown": 1, "fail": 0}[hard]
    failures = sum(c["status"] == "fail" and c["severity"] == "hard" for c in checks)
    unknown = sum(c["status"] == "unknown" and c["severity"] == "hard" for c in checks)
    reward = item["reward"]["score"] if item["reward"] else float("-inf")
    semantic = item["semantic_score"] if item["semantic_score"] is not None else float("-inf")
    return severity, -failures, -unknown, reward, semantic, sum(goal["status"] == "pass" for goal in item["soft_checks"])


class Executor:
    def __init__(self, studio, store, state, turn, budget, deadline, cancellation, status, settings):
        self.studio, self.store, self.state, self.turn = studio, store, state, turn
        self.budget, self.deadline, self.cancel = budget, deadline, cancellation
        self.status, self.settings = status, settings
        self.outputs = {}
        self.evaluation_condition = None

    def check(self):
        if self.cancel.is_set():
            raise StopTask("cancelled")
        if self.deadline <= perf_counter():
            raise StopTask("deadline")
        if self.turn["budget_usage"]["tools"] >= self.budget.tool_calls:
            raise StopTask("tool budget")

    def call(self, name, params, *, phase="execution", step_id=None, control=False):
        if not control:
            self.check()
            bounded_json(params, limit=65_536)
            self.turn["budget_usage"]["tools"] += 1
        self.status(stage=phase, current_tool=name, step_id=step_id)
        reply = self.studio.call(name, params)
        self.turn["tool_calls"].append({"step_id": step_id, "parameters": params, **reply})
        self.status(completed_tool_calls=len(self.turn["tool_calls"]), current_tool=name)
        if reply["status"] != "ok":
            raise ToolFailure(name, reply["error"])
        return reply["result"]

    def reference(self, value):
        if value in {"$current", "$previous", "$audio"}:
            if value not in self.outputs:
                raise ValueError("required session reference is absent")
            return self.outputs[value]
        return self.outputs[value]

    def run_step(self, entry):
        name, p = entry.tool, deepcopy(entry.parameters)
        if "signal" in p:
            p["signal"] = self.reference(p["signal"])
        if "signals" in p:
            p["signals"] = [self.reference(value) for value in p["signals"]]
        if "audio" in p:
            p["audio"] = self.reference(p["audio"])
        if name == "execute_recipe":
            inputs = {key: self.reference(ref) for key, ref in p["inputs"].items()}
            recipe = {"version": VERSION,
                      "inputs": {key: self.studio.resolve(value).wave.canonical_sha256 for key, value in inputs.items()},
                      "steps": p["operations"]}
            p = {"recipe": recipe, "inputs": inputs}
        if name in GENERATION:
            response = self.generate(name, p, entry.step_id)
            if response:
                self.outputs[f"${entry.step_id}.signal"] = response[0][0]
            return response
        response = self.call(name, p, step_id=entry.step_id)
        if name == "search_library" and response["asset_ids"]:
            self.outputs[f"${entry.step_id}.asset"] = response["asset_ids"][0]
        if name in DSP:
            self.outputs[f"${entry.step_id}.signal"] = response["signal"]
        return response

    def generate(self, name, params, step_id):
        self.check()
        remaining = self.budget.ai_attempts - self.turn["budget_usage"]["ai_attempts_reserved"]
        text = name == "generate_text"
        use_cuda = text and self.settings["backend"] == "cuda"
        fallback = use_cuda and self.settings["fallback"] and remaining >= 2
        available = min(remaining - int(fallback), 5 if text else 3)
        if available < 1:
            raise StopTask("generation attempt budget")
        timeout = min(self.deadline - perf_counter(), self.settings["generation_timeout_s"])
        if timeout < .1:
            raise StopTask("deadline")
        target = min(3 if params.get("mode") == "standard" else 1, available)
        opts = {"max_attempts": available, "target": target, "fallback": fallback, "timeout_s": timeout,
                "regenerate": self.settings["regenerate"]}
        if text:
            opts.update(backend=self.settings["backend"], precision="fp16" if use_cuda else "fp32",
                        seeds=[11, 47, 23, 59, 71][:available])
        self.turn["budget_usage"]["ai_attempts_reserved"] += available + int(fallback)
        self.evaluation_condition = {key: params[key] for key in ("text", "audio") if key in params}
        job = self.call(name, {**params, **opts}, step_id=step_id)["job_id"]
        interrupted = False
        # Poll only the job returned by this call. The runtime remains the authority on cancellation.
        while True:
            row = self.studio.runtime.get_job_status(job)
            if row["status"] in TERMINAL:
                break
            if not interrupted and (self.cancel.is_set() or perf_counter() >= self.deadline):
                self.call("cancel_job", {"job_id": job}, phase="cancellation_requested", control=True)
                interrupted = True
            self.status(stage="cancellation_requested" if interrupted else row["stage"], current_tool=name,
                        generation_status=row["status"], job_id=job, completed_generation_candidates=row["candidate_count"])
            if interrupted:
                sleep(.04)
            else:
                self.cancel.wait(.04)
        row["target_met"] = row["candidate_count"] >= row["target_candidates"]
        row["failed_attempts"] = sum(c["status"] == "failed" for c in row["candidates"]) + len(row["fallbacks"])
        self.turn["generation"].append(row)
        self.turn["budget_usage"]["ai_completed_attempts"] += row["completed_attempts"]
        if row["status"] != "completed":
            self.turn["warnings"].append({"generation_status": row["status"], "target_met": row["target_met"],
                                          "failure": row["failure"]})
        rewards = {item["candidate_id"]: item for item in (row.get("preference") or {}).get("ranking", [])}
        results = []
        for candidate in row["candidates"]:
            if candidate["status"] != "valid" or candidate["duplicate_of"]:
                continue
            path = Path(candidate["canonical_path"])
            if file_sha(path) != candidate["canonical_wav_sha256"]:
                raise ValueError("runtime candidate WAV bytes differ")
            decoded = Signal.from_wav(candidate["id"], path)
            signal = Signal(decoded.id, decoded.wave, candidate)
            if signal.wave.canonical_sha256 != candidate["canonical_sha256"]:
                raise ValueError("runtime candidate hash differs")
            reference = self.studio.register_wave(signal)
            origin = "Cache" if candidate["generation_source"] == "cached" else "HapticGen" if text else "Sound2Hap"
            reward = rewards.get(candidate["candidate_id"])
            if reward is not None:
                reward = {**reward, "task": "text" if text else "audio"}
            results.append((reference, origin, reward))
        return results

    def evaluate(self, reference, source, intent, reward=None, *, preserve=False):
        signal = self.studio.resolve(reference)
        if signal.wave.n_samples > round(self.budget.max_output_seconds * 8000):
            self.turn["warnings"].append({"candidate_id": signal.id, "reason": "maximum output duration exceeded"})
            return None
        token = self.store.store_wave(self.state, signal, source, reference=reference)
        candidate = {"signal_id": token, "source": source, "canonical_sha256": signal.wave.canonical_sha256,
                     "constraints": {"hard_constraints": "unknown", "checks": []},
                     "reward": reward, "semantic_score": None, "properties": {}, "soft_checks": []}
        self.turn["candidates"].append(candidate)
        # A stopped task may retain already generated bytes even if its remaining checks were never run.
        try:
            analysis = self.call("analyze_haptic", {"signal": reference}, phase="evaluation")
            candidate["analysis"] = analysis
            candidate["properties"] = analysis["measured_properties"]
            rules = [{"kind": "peak", "min": 0, "max": 1}, *intent.hard_constraints]
            if any(rule["kind"] == "peak" for rule in intent.hard_constraints):
                rules = rules[1:]
            candidate["constraints"] = self.call("check_constraints", {"signal": reference, "constraints": rules},
                                                  phase="evaluation")
            prompt = intent.generation_prompt_en or intent.target_effect
            semantic = self.call("evaluate_semantic", {"signal": reference, "text": prompt}, phase="evaluation")
            candidate["semantic"] = semantic
            candidate["semantic_score"] = semantic.get("scores", [None])[0] if semantic.get("scores") else None
            if source in {"DSP", "Edited / Composed"} and self.evaluation_condition:
                try:
                    reward_result = self.call("evaluate_preference", {"signal": reference, **self.evaluation_condition,
                        "timeout_s": max(.1, min(25, self.deadline - perf_counter()))}, phase="evaluation")
                except ToolFailure as exc:
                    self.turn["warnings"].append({"tool": exc.stage, "detail": str(exc)})
                else:
                    candidate["reward"] = {**reward_result["ranking"][0],
                        "task": "text" if "text" in self.evaluation_condition else "audio"}
                    candidate["reward_evidence"] = reward_result
            for goal in intent.soft_goals:
                trend = candidate["properties"].get("envelope_trend")
                verdict = "unknown" if goal["kind"] != "envelope" else "pass" if trend == goal["value"] else "fail"
                candidate["soft_checks"].append({**goal, "status": verdict})
        except StopTask as exc:
            if not preserve:
                raise
            self.turn.setdefault("termination_reason", str(exc))
        finally:
            self.status(candidate_count=len(self.turn["candidates"]),
                        completed_candidates=[{k: c[k] for k in ("signal_id", "source", "canonical_sha256",
                            "constraints", "properties", "reward", "semantic_score")} | {
                                k: c.get("analysis", {}).get(k) for k in ("waveform_preview", "spectrum_preview")}
                                for c in self.turn["candidates"]])
        return candidate
