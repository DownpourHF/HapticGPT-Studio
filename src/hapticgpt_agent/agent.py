"""Asynchronous HapticGPT design API for a trusted local host."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfile
from threading import Event, RLock
from time import perf_counter
from uuid import uuid4

from hapticgpt.signals import MAX_WAV_BYTES
from hapticgpt_dsp import MAX_FRAMES, Signal
from hapticgpt_studio.cache import file_sha
from hapticgpt_studio.tools import StudioTools

from .executor import Executor, StopTask, ToolFailure, selection_key
from .intent import parse
from .planner import repair
from .policy import DSP, GENERATION, catalog, validate_plan
from .providers import OpenAIProvider, ProviderUnavailable, RuleProvider
from .schemas import Budget, bounded_json
from .session import Sessions, identifier

TERMINAL = {"completed", "partial", "failed", "cancelled", "interrupted"}
DEFAULTS = {"backend": "cuda", "fallback": True, "regenerate": False, "generation_timeout_s": 120}
CURRENT = object()
REVIEW_SECONDS = 90


class DesignAgent:
    def __init__(self, workspace, runtime=None, *, provider=None, budget=None, generation=None, planner_fallback=False):
        self.runtime = runtime
        self.provider = provider if provider is not None else RuleProvider()
        self.planner_fallback = planner_fallback
        self.budget = budget if budget is not None else Budget()
        self.generation = {**DEFAULTS, **(generation or {})}
        if (set(self.generation) != DEFAULTS.keys() or self.generation["backend"] not in {"cpu", "cuda"}
                or any(type(self.generation[k]) is not bool for k in ("fallback", "regenerate"))
                or type(self.generation["generation_timeout_s"]) not in (int, float)
                or not .1 <= self.generation["generation_timeout_s"] <= 600):
            raise ValueError("invalid host generation settings")
        self.store = Sessions(workspace)
        self.lock = RLock()
        self.active = {}
        self.approvals = {}
        self.review_deadlines = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haptic-design")
        self.review_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haptic-review")
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for _, flag, _ in self.active.values():
                flag.set()
        self.pool.shutdown(wait=True)
        self.review_pool.shutdown(wait=True)
        self.store.close()

    def _studio(self, session_id):
        root = self.store.directory(session_id)
        return StudioTools(root / "library", root / "studio", self.runtime)

    def create_session(self):
        with self.lock:
            return self.store.new()["session_id"]

    def get_session(self, session_id):
        with self.lock:
            state = self.store.get(session_id)
            return {**state, "selected_version": self.store.current(state)}

    def _writable(self, session_id):
        if self.closed:
            raise RuntimeError("agent is closed")
        state = self.store.get(session_id)
        if state.get("pending"):
            raise RuntimeError("session already has a running turn")
        return state

    def register_audio(self, session_id, path):
        """Host-only import. A planner only sees the alias $audio."""
        with self.lock:
            state = self._writable(session_id)
            path = Path(path).resolve(strict=True)
            if not path.is_file() or path.suffix.casefold() != ".wav" or path.stat().st_size > MAX_WAV_BYTES:
                raise ValueError("expected a bounded WAV attachment")
            root = self.store.directory(session_id) / "audio"
            root.mkdir(exist_ok=True)
            token = uuid4().hex
            target = root / f"{token}.wav"
            copyfile(path, target)
            if target.stat().st_size > MAX_WAV_BYTES:
                target.unlink()
                raise ValueError("audio attachment exceeds size limit")
            state["attachments"][token] = {"kind": "audio", "sha256": file_sha(target)}
            self.store.save(state)
            return token

    def register_waveform(self, session_id, signal):
        """Host-only registration of a canonical Signal or a local WAV path."""
        with self.lock:
            state = self._writable(session_id)
            if not isinstance(signal, Signal):
                signal = Signal.from_wav("host-waveform", Path(signal))
            if signal.wave.n_samples > MAX_FRAMES:
                raise ValueError("waveform exceeds the Studio duration limit")
            token = self.store.store_wave(state, signal, "Registered input")
            state["attachments"][token] = {"kind": "waveform", "sha256": signal.wave.canonical_sha256}
            self.store.save(state)
            return token

    def submit_message(self, session_id, user_message, *, attachment_id=None, budget=None, base_version_id=CURRENT,
                       review_plan=False, request_id=None):
        if not isinstance(user_message, str) or not user_message.strip() or len(user_message) > 512:
            raise ValueError("message must contain 1–512 characters")
        bounded_json(user_message, limit=4096)
        if budget is not None and not isinstance(budget, Budget):
            raise TypeError("budget must be a Budget")
        with self.lock:
            if request_id is not None:
                identifier(request_id)
                saved = self.store.get(session_id)
                for record in [saved.get("pending") or {}, *saved["turns"]]:
                    if record.get("request_id") == request_id:
                        if (record["user_message"], record["attachment_id"], record.get("review_plan",False)) != (
                                user_message,attachment_id,review_plan):
                            raise ValueError("Request ID already belongs to a different message")
                        return record["turn_id"]
            state = self._writable(session_id)
            if len(self.active) >= 16:
                raise RuntimeError("agent queue is full")
            if review_plan and self.approvals:
                raise RuntimeError("Another plan is waiting for review; execute or cancel it first")
            if attachment_id is not None and identifier(attachment_id) not in state["attachments"]:
                raise ValueError("attachment is not registered in this session")
            current = (self.store.current(state) if base_version_id is CURRENT else
                       self._version(state, base_version_id) if base_version_id is not None else None)
            turn_id = uuid4().hex
            queued = {"turn_id": turn_id, "session_id": session_id, "user_message": user_message,
                      "status": "queued", "attachment_id": attachment_id,
                      "base_version_id": current["version_id"] if current else None,
                      "review_plan": review_plan, "request_id": request_id}
            flag, started = Event(), perf_counter()
            state["pending"] = queued
            self.store.save(state)
            self.active[turn_id] = (started, flag, deepcopy(queued))
            if review_plan:
                self.approvals[turn_id] = Event()
            pool = self.review_pool if review_plan else self.pool
            pool.submit(self._run, state, queued, current, flag, budget or self.budget, started)
            return turn_id

    def approve_plan(self, session_id, turn_id):
        with self.lock:
            row = self.get_agent_status(session_id, turn_id)
            if row.get("stage") != "awaiting_approval" or row["cancellation_requested"]:
                raise RuntimeError("This plan is no longer awaiting approval")
            if perf_counter() >= self.review_deadlines[turn_id]:
                raise RuntimeError("This plan has expired; submit the request again")
            state = self.store.get(session_id)
            selected = self.store.current(state)
            if (state.get("pending") or {}).get("turn_id") != turn_id or (
                    selected or {}).get("version_id") != row.get("base_version_id"):
                raise RuntimeError("The project version changed; submit a new plan for the selected version")
            self.approvals[turn_id].set()
            self.active[turn_id][2]["stage"] = "approved"
            return self.get_agent_status(session_id, turn_id)

    def get_agent_status(self, session_id, turn_id):
        with self.lock:
            identifier(turn_id)
            active = self.active.get(turn_id)
            if active and active[2]["session_id"] == session_id:
                started, flag, row = active
                return {**deepcopy(row), "elapsed_s": perf_counter()-started, "cancellation_requested": flag.is_set()}
            turn = self._turn(self.store.get(session_id), turn_id)
            return {k: deepcopy(turn[k]) for k in ("session_id", "turn_id", "status", "elapsed_s",
                                                   "cancellation_requested", "design_status", "error") if k in turn}

    def get_agent_result(self, session_id, turn_id):
        with self.lock:
            status = self.get_agent_status(session_id, turn_id)
            if turn_id in self.active:
                return status
            return self._turn(self.store.get(session_id), turn_id) if status["status"] in TERMINAL else status

    def cancel_agent_task(self, session_id, turn_id):
        with self.lock:
            status = self.get_agent_status(session_id, turn_id)
            if status["status"] not in TERMINAL:
                self.active[turn_id][1].set()
                self.active[turn_id][2]["stage"] = "cancellation_requested"
            return self.get_agent_status(session_id, turn_id)

    def _turn(self, state, id):
        identifier(id)
        return next((row for row in state["turns"] if row["turn_id"] == id), None) or self._unknown("turn")

    @staticmethod
    def _unknown(kind):
        raise KeyError(f"unrecognized {kind} in this session")

    def _version(self, state, id):
        identifier(id)
        return next((v for v in state["versions"] if v["version_id"] == id), None) or self._unknown("version")

    def rerun(self, session_id, turn_id):
        with self.lock:
            old = self._turn(self.store.get(session_id), turn_id)
            return self.submit_message(session_id, old["user_message"], attachment_id=old["attachment_id"],
                                       budget=Budget(**old["parsed_intent"]["budget"]) if old.get("parsed_intent") else None,
                                       base_version_id=old["base_version_id"])

    def list_candidates(self, session_id, turn_id):
        row = self.get_agent_result(session_id, turn_id)
        return row.get("candidates", row.get("completed_candidates", []))

    def select_candidate(self, session_id, turn_id, signal_id):
        with self.lock:
            state = self._writable(session_id)
            turn = self._turn(state, turn_id)
            candidate = next((c for c in turn["candidates"] if c["signal_id"] == signal_id), None)
            if not candidate or not candidate["properties"]:
                raise ValueError("candidate is unavailable or has not been measured")
            version = self.store.append_version(state, candidate, turn["parsed_intent"], turn_id)
            state.setdefault("actions", []).append({"action": "select_candidate", "turn_id": turn_id,
                                                   "version_id": version["version_id"], "signal_id": signal_id})
            self.store.save(state)
            return version

    def get_signal(self, session_id, signal_id, *, samples=False):
        """Return actual measured bytes as canonical Float32-valued samples when requested."""
        with self.lock:
            state = self.store.get(session_id)
            with self._studio(session_id) as studio:
                reference = self.store.resolve(state, signal_id, studio)
                signal = studio.resolve(reference)
                properties = {"signal_id": signal_id, "canonical_sha256": signal.wave.canonical_sha256,
                              "sample_rate_hz": 8000, "frames": signal.wave.n_samples,
                              "provenance": signal.provenance, "source": state["signals"][signal_id]["source"]}
                if samples:
                    properties["samples"] = list(signal.wave.samples)
                return properties

    def get_export(self, session_id, artifact_id):
        """Resolve an artifact for a trusted host. Each export is scoped to its owning session."""
        with self.lock:
            state = self.store.get(session_id)
            identifier(artifact_id)
            for turn in state["turns"]:
                for call in turn.get("tool_calls", []):
                    result = call.get("result") or {}
                    if call["tool"] == "export_asset" and result.get("artifact_id") == artifact_id:
                        path = self.store.directory(session_id) / "studio" / "exports" / f"{artifact_id}.wav"
                        if file_sha(path) != result["wav_sha256"]:
                            raise ValueError("export bytes differ")
                        return path
            return self._unknown("export")

    def undo(self, session_id):
        return self.submit_message(session_id, "Undo")

    def redo(self, session_id):
        return self.submit_message(session_id, "Redo")

    def save_current_asset(self, session_id, name="Designed haptic effect"):
        return self.submit_message(session_id, f"Save {name}")

    def export_current_signal(self, session_id):
        return self.submit_message(session_id, "Export current waveform")

    def _run(self, state, queued, selected, cancellation, budget, started):
        turn_id = queued["turn_id"]
        turn = {**queued, "parsed_intent": None, "design_plan": [], "tool_calls": [], "candidates": [],
                "generation": [], "corrections": [], "warnings": [], "error": None, "design_status": "unknown",
                "budget_usage": dict(tools=0, llm_calls=0, ai_attempts_reserved=0, ai_completed_attempts=0, corrections=0),
                "provider_identity": self.provider.identity, "generation_settings": self.generation.copy(),
                "model_identity": [], "human_perception_verified": False, "selected_signal": None}

        def status(**fields):
            with self.lock:
                self.active[turn_id][2].update(status="running", **deepcopy(fields))

        status(stage="planning")
        deadline = started + budget.seconds
        cancelled = False
        try:
            if cancellation.is_set():
                raise StopTask("cancelled")
            if deadline <= perf_counter():
                raise StopTask("deadline")
            with self._studio(state["session_id"]) as studio:
                ex = Executor(studio, self.store, state, turn, budget, deadline, cancellation, status, self.generation)
                self._design(ex, selected, status)
        except StopTask as exc:
            cancelled = str(exc) == "cancelled"
            turn["termination_reason"] = str(exc)
        except Exception as exc:
            turn["error"] = {"stage": getattr(exc, "stage", "agent"), "code": type(exc).__name__, "detail": str(exc)}
            if isinstance(exc, ProviderUnavailable):
                turn["error"].update(stage="planner", category=exc.code, http_status=exc.http_status)
        with self.lock:
            self.approvals.pop(turn_id, None)
            self.review_deadlines.pop(turn_id, None)
            cancelled = cancelled or cancellation.is_set()
            if cancelled:
                turn["termination_reason"] = "cancelled"
            candidates = turn["candidates"]
            chosen = max(candidates, key=selection_key) if candidates else None
            if chosen:
                turn.update(selected_signal=chosen["signal_id"], design_status=chosen["constraints"]["hard_constraints"])
                if chosen["properties"] and not cancelled:
                    version = self.store.append_version(state, chosen, turn["parsed_intent"], turn_id)
                    turn["version_id"] = version["version_id"]
            generation_failed = any(g["status"] in {"failed", "cancelled"} for g in turn["generation"])
            target_missed = any(not g["target_met"] for g in turn["generation"])
            if cancelled:
                outcome = "partial" if candidates else "cancelled"
            elif generation_failed or turn["error"] or turn.get("termination_reason"):
                outcome = "partial" if candidates else "failed"
            elif target_missed or (chosen and turn["design_status"] != "pass") or turn.get("no_match"):
                outcome = "partial"
            else:
                outcome = "completed"
            turn.update(status=outcome, elapsed_s=perf_counter()-started, cancellation_requested=cancelled)
            turn["model_identity"] = [{"runtime_version": g["runtime_version"], "backend": g["backend"],
                                       "precision": g["precision"], "instance": g.get("model_instance"),
                                       "generators": sorted({c["generator_id"] for c in g["candidates"]})}
                                      for g in turn["generation"]]
            state["turns"].append(turn)
            state.pop("pending")
            try:
                self.store.save(state)
            except OSError as exc:
                # Keep a status report for this host. On restart the durable pending row is marked interrupted.
                self.active[turn_id][2].update(status="interrupted", error={"stage": "session_write", "detail": str(exc)})
                return
            self.active.pop(turn_id)

    def _design(self, ex, selected, status):
        state, turn, studio = ex.state, ex.turn, ex.studio
        attachment = turn["attachment_id"]
        kind = state["attachments"][attachment]["kind"] if attachment else None
        current_id = attachment if kind == "waveform" else selected["signal_id"] if selected else None
        started = perf_counter()
        intent = parse(turn["user_message"], current_id, selected["intent"] if selected else None, ex.budget,
                       audio=kind == "audio", waveform=kind == "waveform")
        turn["parsed_intent"] = asdict(intent)
        status(intent=turn["parsed_intent"])
        if "current signal" in intent.missing:
            raise ValueError("the requested operation needs a selected or attached waveform")
        if any(item.startswith("audio-driven design requires") for item in intent.missing):
            raise ValueError(intent.missing[-1])
        if intent.operation in {"undo", "redo"}:
            ex.check()
            offset = -1 if intent.operation == "undo" else 1
            target = self.store.current(state, offset)
            if target is None:
                raise ValueError(f"no {intent.operation} version")
            state["cursor"] += offset
            turn.update(selected_signal=target["signal_id"], version_id=target["version_id"],
                        design_status=target["constraints"]["hard_constraints"])
            return
        ex.check()
        if not studio.service.store.list_assets():
            initialized = studio.service.initialize()
            if initialized["status"] != "ok":
                raise RuntimeError("standard library initialization failed")
        if current_id:
            ex.outputs["$current"] = self.store.resolve(state, current_id, studio)
        previous = self.store.current(state, -1)
        if previous and intent.operation == "compare":
            ex.outputs["$previous"] = self.store.resolve(state, previous["signal_id"], studio)
        if kind == "audio":
            path = self.store.directory(state["session_id"]) / "audio" / f"{attachment}.wav"
            if file_sha(path) != state["attachments"][attachment]["sha256"]:
                raise ValueError("registered audio bytes differ")
            ex.outputs["$audio"] = studio.register_audio(path)
        current = {"properties": selected["properties"]} if selected and kind != "waveform" else None
        if kind == "waveform" and intent.operation == "edit":
            analysis = ex.call("analyze_haptic", {"signal": ex.outputs["$current"]}, phase="planning")
            current = {"properties": analysis["measured_properties"]}
        def validate(steps):
            self._validate_steps(steps, intent, ex.budget, has_audio=kind == "audio", current=bool(current_id),
                                 previous=bool(previous and intent.operation == "compare"))

        exact_dsp = intent.change in {"timed_design", "window_edit", "charge_sequence", "tail_gain", "overlay_impacts", "library_sequence"}
        if self.provider.network and intent.operation in {"create", "edit", "retrieve"} and not exact_dsp:
            steps, provider = self._online_plan(ex, intent, current, validate)
        else:
            active_provider = RuleProvider() if self.provider.network or exact_dsp else self.provider
            steps, provider = active_provider.propose(intent, current, catalog(intent.operation, intent.strategy),
                                                       max(.01, ex.deadline-perf_counter()))
        turn["provider_identity"] = provider["provider"]
        turn["provider"] = provider
        turn["planner_source"] = ("online_response" if self.provider.network and provider.get("api") else
                                  "fixture" if provider["provider"].startswith("fixture/") else "offline_rule")
        validate(steps)
        generations = [entry for entry in steps if entry.tool in GENERATION]
        if generations and generations[0].tool == "generate_text":
            intent.generation_prompt_en = generations[0].parameters["text"]
            intent.missing = [item for item in intent.missing if not item.startswith("English")]
        turn.update(parsed_intent=asdict(intent), design_plan=[asdict(entry) for entry in steps],
                    planning_elapsed_s=perf_counter()-started)
        if turn["review_plan"] and intent.operation in {"create", "edit", "retrieve"}:
            ex.check()
            started_review = perf_counter()
            deadline = started_review + REVIEW_SECONDS
            turn_id = turn["turn_id"]
            with self.lock:
                self.review_deadlines[turn_id] = deadline
            status(stage="awaiting_approval", design_plan=turn["design_plan"], intent=turn["parsed_intent"],
                   provider_identity=turn["provider_identity"])
            approval = self.approvals[turn_id]
            while not approval.wait(max(0,min(.1,deadline-perf_counter()))):
                if ex.cancel.is_set():
                    raise StopTask("cancelled")
                if perf_counter() >= deadline:
                    raise StopTask("plan approval expired")
            turn["approval_wait_s"] = perf_counter()-started_review
            ex.deadline += turn["approval_wait_s"]
            ex.check()
        status(stage="execution", design_plan=turn["design_plan"], intent=turn["parsed_intent"])
        final_dsp = next((entry for entry in reversed(steps) if entry.tool in DSP), None)
        for entry in steps:
            response = ex.run_step(entry)
            if entry.tool in GENERATION:
                for ref, source, reward in response:
                    ex.evaluate(ref, source, intent, reward, preserve=True)
            elif entry is final_dsp:
                history = response.get("history", [])
                composed = (any(item["inputs"] or item["type"] == "adjust_frequency" for item in history)
                            or intent.operation == "edit")
                source = "Edited / Composed" if composed else "DSP"
                ex.evaluate(response["signal"], source, intent, preserve=True)
            elif intent.operation == "retrieve" and entry.tool == "search_library":
                if response["asset_ids"]:
                    for ref in response["asset_ids"]:
                        ex.evaluate(ref, "Library", intent, preserve=True)
                else:
                    turn["no_match"] = True
                    turn["warnings"].append({"reason": "no matching library asset"})
        if intent.operation in {"create", "edit"} and turn["candidates"]:
            self._correct(ex, intent)
        if perf_counter() >= ex.deadline:
            raise StopTask("deadline")

    def _online_plan(self, ex, intent, current, validate):
        if ex.budget.llm_calls < 1:
            raise StopTask("LLM planning budget")
        turn = ex.turn
        attempts = turn["planner_attempts"] = []
        tools = catalog(intent.operation, intent.strategy, ex.budget.max_output_seconds)
        repair_code = None
        for index in range(min(2, ex.budget.llm_calls)):
            ex.check()
            status = getattr(self.provider, "config", None)
            ex.status(stage="planning_recovery" if index else "online_planning", planner_attempt=index + 1,
                      requested_model=getattr(status, "model", None), requested_reasoning_effort=getattr(status, "effort", None))
            turn["budget_usage"]["llm_calls"] += 1
            reserve = 60 if intent.strategy == "ai-first" else 4
            remaining = max(.01, ex.deadline - perf_counter() - reserve)
            options = {"repair_code": repair_code} if repair_code and isinstance(self.provider, OpenAIProvider) else {}
            receipt = None
            try:
                steps, receipt = self.provider.propose(intent, current, tools, min(23 if index else 32, remaining),
                                                       **options)
                validate(steps)
            except ProviderUnavailable as exc:
                failure, retry = exc, exc.recoverable
                receipt = exc.request_receipt
            except ValueError as exc:
                detail = str(exc)
                category = "signal_reference" if any(text in detail for text in ("reference", "$current", "$audio")) else "tool_validation"
                failure, retry = ProviderUnavailable(detail, category), True
            else:
                attempts.append({**receipt, "outcome": "accepted"})
                return steps, receipt
            turn["online_attempt"] = receipt
            attempts.append({**(receipt or {}), "outcome": "rejected", "category": failure.code, "detail": str(failure)})
            repair_code = (f"{failure.code}: {str(failure)[:200]}" if failure.code in
                           {"signal_reference", "tool_validation"} else failure.code)
            if not retry or ex.deadline - perf_counter() < reserve + 8:
                break
        if not self.planner_fallback:
            raise failure
        ex.check()
        turn["planner_fallback"] = {"status": "offline_rule", "detail": str(failure), "code": failure.code}
        ex.status(stage="offline_planning")
        return RuleProvider().propose(intent, current, tools, max(.01, ex.deadline-perf_counter()))

    @staticmethod
    def _validate_steps(steps, intent, budget, *, has_audio, current, previous):
        if not steps:
            raise ValueError("planning returned no executable tools")
        validate_plan(steps, intent, budget, has_audio=has_audio, current=current, previous=previous)
        if sum(entry.tool in GENERATION for entry in steps) > 1:
            raise ValueError("one generation condition per turn keeps candidate Rewards comparable")
        if intent.operation == "create" and not any(entry.tool in DSP | GENERATION for entry in steps):
            raise ValueError("create plan must produce a waveform")
        if intent.operation == "edit" and (not any(entry.tool in DSP for entry in steps)
                or not any("$current" in entry.input_references for entry in steps)):
            raise ValueError("edit plan must use the currently selected waveform")
        if intent.operation in {"save", "export"} and len(steps) != 1:
            raise ValueError("asset operation requires exactly one tool")

    def _correct(self, ex, intent):
        turn = ex.turn
        for attempt in range(1, ex.budget.corrections+1):
            original = max(turn["candidates"], key=selection_key)
            if original["constraints"]["hard_constraints"] != "fail":
                return
            action = repair(original, intent, attempt)
            if action is None:
                return
            prior = (turn["corrections"][-1] if turn["corrections"] else None)
            if prior and prior["before"]["signal_id"] == original["signal_id"] and prior["action"]["tool"] == action.tool:
                return
            ex.check()
            validate_plan([action], intent, ex.budget, current=True, repair=True)
            ex.outputs["$current"] = self.store.resolve(ex.state, original["signal_id"], ex.studio)
            row = {"round": attempt, "trigger": [c for c in original["constraints"]["checks"] if c["status"] == "fail"],
                   "action": asdict(action), "before": deepcopy(original), "after": None, "retained": False}
            turn["corrections"].append(row)
            turn["budget_usage"]["corrections"] += 1
            response = ex.run_step(action)
            changed = ex.evaluate(response["signal"], "DSP" if not action.input_references else "Edited / Composed",
                                  intent, preserve=True)
            if changed:
                row.update(after=deepcopy(changed), retained=selection_key(changed) > selection_key(original))
