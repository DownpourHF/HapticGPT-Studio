"""HTTP API and built Studio UI, bound to a single loopback host."""

from contextlib import asynccontextmanager, contextmanager
from hashlib import sha256
from hmac import compare_digest
from io import BytesIO
import json
import re
import os
from pathlib import Path
from secrets import token_urlsafe
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from psutil import Process

from hapticgpt.signals import decode, write_float_wav
from hapticgpt_dsp import MAX_FRAMES, Signal
from hapticgpt_devices import Recipe
from hapticgpt_devices.playback import SIM_ID
from hapticgpt_prompt import PromptError
from hapticgpt_studio.worker import publish

from . import previews
from .experience import preset
from .host import REPO, UPLOAD_LIMIT, StudioHost, public, v3_result, read
from .lifecycle import workspace_identity
from .schemas import (AssetEdit, AudioRequest, DeviceConnect, DeviceGain, DevicePlay, DeviceRender, ProjectArchive, SignalHandoff,
                      DeviceSimulation, Edit, LanguagePreference, Message, Play, PreparePrompt, Settings, TextRequest, Title, Warmup)


def create_app(workspace=None, config=None, dist=None, demo_root=None, demo_review=None, port=8765, dev_port=None,
               local_control=False, startup_preload=True, simulation_only=False):
    workspace = Path(workspace or REPO / "runs/studio")
    config = Path(config or REPO / "configs/studio/phase9a.json")
    dist = Path(dist or REPO / "studio/dist")
    token = token_urlsafe(32)
    hosts = {f"{host}:{number}" for host in ("127.0.0.1", "localhost") for number in (port, dev_port) if number}
    origins = {f"http://{host}" for host in hosts}
    identity = workspace_identity(workspace)

    @asynccontextmanager
    async def lifespan(app):
        studio = await run_in_threadpool(StudioHost, workspace, config,
                                         Path(demo_root or REPO / "runs/phase9b-demo-release"),
                                         Path(demo_review or REPO / "review/phase_9b"), startup_preload=startup_preload)
        app.state.studio = studio
        owner = studio.root / "host-owner.json"
        try:
            if local_control:
                publish(owner, {**identity, "run_id": studio.run_id, "pid": os.getpid(), "port": port,
                                "started_at": Process().create_time()})
            yield
        finally:
            try:
                await run_in_threadpool(studio.close)
            finally:
                if local_control:
                    if read(owner, {}).get("run_id") == studio.run_id:
                        owner.unlink(missing_ok=True)
                    (studio.root / f"stop-{studio.run_id}.json").unlink(missing_ok=True)

    app = FastAPI(title="HapticGPT Studio", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_boundary(request: Request, call_next):
        host = request.headers.get("host")
        origin = request.headers.get("origin")
        fetch_site = request.headers.get("sec-fetch-site")
        mutating = request.method not in {"GET", "HEAD"}
        supplied = request.headers.get("x-studio-token", "").encode()
        if host not in hosts or (origin and origin not in origins) or fetch_site == "cross-site":
            return JSONResponse({"detail": "Studio accepts loopback requests only."}, status_code=403)
        if mutating and not compare_digest(supplied, token.encode()):
            return JSONResponse({"detail": "Studio request token is missing or expired. Reload the page."}, status_code=403)
        if mutating and getattr(app.state, "stopping", False):
            return JSONResponse({"detail": "Studio is shutting down."}, status_code=503)
        if mutating and request.headers.get("content-type", "").startswith("application/json"):
            # Bound even chunked requests before FastAPI decodes JSON.
            chunks = bytearray()
            async for chunk in request.stream():
                chunks.extend(chunk)
                if len(chunks) > 65536:
                    return JSONResponse({"detail": "JSON body exceeds 64 KiB."}, status_code=413)
            request._body = bytes(chunks)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def studio():
        return app.state.studio

    @app.exception_handler(ValueError)
    @app.exception_handler(KeyError)
    @app.exception_handler(FileNotFoundError)
    @app.exception_handler(FileExistsError)
    @app.exception_handler(PermissionError)
    @app.exception_handler(RuntimeError)
    def expected_error(_: Request, error: Exception):
        code = ({KeyError: 404, FileNotFoundError: 404, PermissionError: 403, FileExistsError: 409,
                 RuntimeError: 409}).get(type(error), 422)
        detail = "Requested resource is unavailable." if isinstance(error, (KeyError, FileNotFoundError)) else str(error)
        return JSONResponse({"detail": detail, "code": type(error).__name__}, status_code=code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        if request.url.path.endswith(("/prompt/prepare", "/generate/text")):
            return JSONResponse({"detail": "prompt_invalid_input", "code": "prompt_invalid_input"}, status_code=422)
        return await request_validation_exception_handler(request, error)

    @app.exception_handler(PromptError)
    def prompt_error(_: Request, error: PromptError):
        status = 409 if error.code in {"prompt_busy", "prompt_stale"} else 422
        return JSONResponse({"detail": error.code, "code": error.code}, status_code=status)

    @app.get("/api/health")
    def health():
        return {**identity, "status": "stopping" if getattr(app.state, "stopping", False) else "ok",
                "phase": "10B-1", "startup_s": studio().startup_s, "run_id": studio().run_id, "pid": os.getpid()}

    @app.get("/api/bootstrap")
    def bootstrap():
        return {"token": token, "settings": studio().settings.model_dump(), "provider": studio().provider_status()}

    @app.get("/api/system")
    def system():
        return {**health(), "models": studio().models(), "provider": studio().provider_status(),
                "device": studio().device.status(), "workspace": studio().root.name,
                "resources": studio().process_resources()}

    @app.get("/api/models")
    def models():
        return studio().models()

    @app.post("/api/models/warmup", status_code=202)
    def warmup(body: Warmup):
        return studio().warmup(body.task, body.backend)

    @app.post("/api/models/startup", status_code=202)
    def startup_warmup():
        return studio().startup_warmup()

    @app.get("/api/models/runtime")
    def runtime_status():
        return studio().runtime_status()

    @app.post("/api/models/release")
    def release_idle():
        return studio().runtime.release_idle()

    @app.get("/api/provider")
    def provider():
        return studio().provider_status()

    @app.post("/api/provider/test")
    def provider_test():
        return studio().test_provider()

    @app.get("/api/settings")
    def get_settings():
        return studio().settings.model_dump()

    @app.patch("/api/settings/language")
    def set_language(body: LanguagePreference):
        return studio().update_language(body.language)

    @app.put("/api/settings")
    def set_settings(body: Settings):
        return studio().update_settings(body)

    @app.get("/api/sessions")
    def sessions(archived: bool = False):
        return studio().sessions(archived)

    @app.post("/api/sessions", status_code=201)
    def new_session(body: Title):
        return studio().create_session(body.name)

    @app.get("/api/sessions/{session}")
    def session_detail(session: str):
        return studio().session(session)

    @app.patch("/api/sessions/{session}")
    def rename(session: str, body: Title):
        return studio().rename(session, body.name)

    @app.post("/api/sessions/{session}/duplicate", status_code=201)
    def duplicate(session: str, body: Title):
        return studio().duplicate(session, body.name)

    @app.patch("/api/sessions/{session}/archive")
    def archive(session: str, body: ProjectArchive):
        return studio().archive(session, body.archived)

    @app.post("/api/sessions/{session}/messages", status_code=202)
    def message(session: str, body: Message):
        return {"turn_id": studio().agent.submit_message(session, body.message, attachment_id=body.attachment,
                                                         review_plan=body.review_plan, request_id=body.request_id)}

    @app.post("/api/sessions/{session}/turns/{turn}/approve")
    def approve(session: str, turn: str):
        return public(studio().agent.approve_plan(session, turn))

    @app.get("/api/sessions/{session}/turns/{turn}/status")
    def turn_status(session: str, turn: str):
        return public(studio().agent.get_agent_status(session, turn))

    @app.get("/api/sessions/{session}/turns/{turn}")
    def turn_result(session: str, turn: str):
        return public(studio().agent.get_agent_result(session, turn))

    @app.post("/api/sessions/{session}/turns/{turn}/cancel")
    def cancel_turn(session: str, turn: str):
        return public(studio().agent.cancel_agent_task(session, turn))

    @app.get("/api/sessions/{session}/turns/{turn}/candidates")
    def turn_candidates(session: str, turn: str):
        return public(studio().agent.list_candidates(session, turn))

    @app.post("/api/sessions/{session}/turns/{turn}/select/{signal}")
    def select_turn(session: str, turn: str, signal: str):
        return public(studio().agent.select_candidate(session, turn, signal))

    @app.post("/api/sessions/{session}/turns/{turn}/rerun", status_code=202)
    def rerun(session: str, turn: str):
        return {"turn_id": studio().agent.rerun(session, turn)}

    @app.post("/api/sessions/{session}/history/{action}", status_code=202)
    def history(session: str, action: str):
        if action not in {"undo", "redo"}:
            raise ValueError("use undo or redo")
        return {"turn_id": getattr(studio().agent, action)(session)}

    @app.post("/api/sessions/{session}/versions/{version}/restore")
    def restore_version(session: str, version: str):
        with studio().agent.lock:
            state = studio().agent._writable(session)
            reference = studio().agent._version(state, version)
            selected = studio().agent.store.append_version(state, reference, reference.get("intent"), None)
            studio().agent.store.save(state)
            return public(selected)

    async def with_upload(request, callback):
        kind = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if kind not in {"audio/wav", "audio/x-wav", "audio/wave", "application/octet-stream"}:
            raise HTTPException(415, "Upload a WAV file.")
        with NamedTemporaryFile(dir=studio().root, suffix=".wav", delete=False) as handle:
            path = Path(handle.name)
            try:
                count = 0
                async for chunk in request.stream():
                    count += len(chunk)
                    if count > UPLOAD_LIMIT:
                        raise HTTPException(413, "WAV exceeds the 24 MiB upload limit.")
                    handle.write(chunk)
                handle.close()
                return await run_in_threadpool(callback, path)
            finally:
                handle.close()
                path.unlink(missing_ok=True)

    @app.post("/api/sessions/{session}/audio", status_code=201)
    async def upload_audio(session: str, request: Request):
        return await with_upload(request, lambda path: studio().attach_audio(session, path))

    @app.post("/api/sessions/{session}/audio-demo", status_code=201)
    def attach_demo(session: str):
        return studio().attach_audio(session, studio().audio_demo)

    @app.get("/api/sessions/{session}/audio/{attachment}")
    def listen(session: str, attachment: str):
        return FileResponse(studio().audio(session, attachment), media_type="audio/wav")

    @app.get("/api/sessions/{session}/audio/{attachment}/preview")
    def audio_wave(session: str, attachment: str):
        return previews.audio_preview(decode(studio().audio(session, attachment)))

    @app.post("/api/sessions/{session}/waveform", status_code=201)
    async def upload_haptic(session: str, request: Request):
        def attach(path):
            wave = Signal.from_wav("user-import", path)
            if wave.wave.n_samples > MAX_FRAMES:
                raise ValueError("Studio haptic waveforms must be at most ten seconds")
            return public(studio().commit(session, wave, "Imported WAV"))
        return await with_upload(request, attach)

    @app.post("/api/sessions/{session}/prompt/prepare")
    def prepare_prompt(session: str, body: PreparePrompt):
        return studio().prepare_prompt(session, body.text)

    @app.post("/api/sessions/{session}/generate/text", status_code=202)
    def text_generation(session: str, body: TextRequest):
        return studio().start_job(session, body)

    @app.post("/api/sessions/{session}/generate/audio", status_code=202)
    def audio_generation(session: str, body: AudioRequest):
        return studio().start_job(session, body)

    @app.get("/api/sessions/{session}/jobs/{job}")
    @app.get("/api/sessions/{session}/jobs/{job}/status")
    def job_state(session: str, job: str):
        return studio().job(session, job)

    @app.post("/api/sessions/{session}/jobs/{job}/cancel")
    def cancel_job(session: str, job: str):
        return studio().cancel_job(session, job)

    @app.post("/api/sessions/{session}/jobs/{job}/candidates/{ordinal}/select")
    def select_job(session: str, job: str, ordinal: int):
        status = studio().job(session, job)
        info = next((row for row in status["valid_candidates"] if row["ordinal"] == ordinal), None)
        if not info:
            raise KeyError("candidate")
        request = status.get("request") or {}
        return public(studio().commit(session, studio().candidate(session, job, ordinal), info["source"],
                                     properties=info["properties"], reward=info["reward"],
                                     selection={"job_id":job,"candidate_id":info["candidate_id"],
                                                "attachment":request.get("attachment")}))

    @app.post("/api/sessions/{session}/dsp")
    def dsp_edit(session: str, body: Edit):
        return public(studio().edit(session, body))

    def asset_signal(library, asset):
        row = v3_result(library.get_asset(asset))
        return Signal(asset, library.store.read_wave(asset), row["provenance"])

    @contextmanager
    def library_for(asset):
        with studio().library_lock, studio().library() as library:
            if library.get_asset(asset)["status"] != "not_found":
                yield library
                return
        with studio().library_lock, studio().library(audit=True) as library:
            yield library

    @app.get("/api/library")
    def assets(q: str = "", source: str | None = None, category: str | None = None,
               min_s: float | None = Query(None, ge=0), max_s: float | None = Query(None, gt=0),
               favorites: bool = False, tag: str | None = Query(None,max_length=100)):
        filters = {"category": category, "source": source, "min_s": min_s, "max_s": max_s}
        if source == "ai-generated":
            filters["source"] = "my-library"
        audit = source == "hapticcap-audit"
        if audit and (studio().audit_root is None or not (studio().audit_root / "library.sqlite3").is_file()):
            return []
        with studio().library_lock, studio().library(audit=audit) as library:
            rows = v3_result(library.search_library(q, 50, **filters) if q else library.list_assets(**filters)) or []
            marked = read(studio().favorites_path, [])
            result = []
            for hit in rows:
                row = library.store.get_asset(hit["asset_id"])
                if (favorites and row["asset_id"] not in marked) or (source == "ai-generated" and not row["ai_generated"]):
                    continue
                if tag and tag.casefold() not in {value.casefold() for value in row["tags"]}:
                    continue
                props = row["signal_analysis"]
                preview = None
                try:
                    preview = previews.waveform(library.store.read_wave(row["asset_id"]), 0, None, 64)
                except FileNotFoundError:
                    pass
                result.append({**hit, "favorite": row["asset_id"] in marked, "ai_generated": row["ai_generated"],
                               "dominant_hz": props.get("dominant_hz"),
                               "peak_relative":props.get("peak_relative"), "rms_relative":props.get("rms_relative"),
                               "preview":preview})
            return public(result)

    @app.get("/api/library/{asset}")
    def asset_detail(asset: str):
        with library_for(asset) as library:
            return public(v3_result(library.get_asset(asset)))

    @app.get("/api/library/{asset}/export")
    def export_asset(asset: str):
        with library_for(asset) as library:
            row = v3_result(library.get_asset(asset))
            if row["source"] == "hapticcap-audit":
                raise PermissionError("HapticCap Local export is restricted")
            return wav_response(asset_signal(library, asset))

    @app.patch("/api/library/{asset}")
    def update_asset(asset: str, body: AssetEdit):
        with studio().library_lock, studio().library() as library:
            return public(v3_result(library.update_asset(asset, **body.model_dump(exclude_none=True))))

    @app.delete("/api/library/{asset}")
    def delete_asset(asset: str):
        with studio().library_lock, studio().library() as library:
            envelope = library.delete_user_asset(asset)
            return {**v3_result(envelope), "warnings": envelope["warnings"]}

    @app.post("/api/library/{asset}/favorite")
    def favorite(asset: str):
        with library_for(asset) as library:
            v3_result(library.get_asset(asset))
            favorites = set(read(studio().favorites_path, []))
            if asset in favorites:
                favorites.remove(asset)
            else:
                favorites.add(asset)
            publish(studio().favorites_path, sorted(favorites))
            return {"favorite": asset in favorites}

    @app.post("/api/library/import", status_code=201)
    async def library_import(request: Request, name: str = Query("Imported haptic WAV", min_length=1, max_length=128)):
        def save(path):
            raw = decode(path)
            if raw.n_frames / raw.sample_rate_hz > 10:
                raise ValueError("Studio haptic waveforms must be at most ten seconds")
            with studio().library_lock, studio().library() as library:
                if len(library.store.list_assets()) >= 256:
                    raise RuntimeError("Studio library limit of 256 assets reached")
                return public(v3_result(library.import_asset(path, name=name, strict=True)))
        return await with_upload(request, save)

    @app.post("/api/sessions/{session}/library/{asset}")
    def use_asset(session: str, asset: str):
        with library_for(asset) as library:
            row = v3_result(library.get_asset(asset))
            signal = asset_signal(library, asset)
        if row["source"] == "hapticcap-audit":
            raise PermissionError("HapticCap Local assets are restricted to analysis")
        return public(studio().commit(session, signal, "Library · " + row["name"]))

    @app.post("/api/sessions/{session}/signals/{token_id}/save", status_code=201)
    def save_asset(session: str, token_id: str, body: Title):
        signal = studio().signal(session, token_id)
        p = signal.provenance
        with studio().library_lock, studio().library() as library:
            if len(library.store.list_assets()) >= 256:
                raise RuntimeError("Studio library limit of 256 assets reached")
            if p.get("origin") == "generated_unrated":
                raw, canonical = (studio().recorded_path(p[k], studio().root) for k in ("raw_path", "canonical_path"))
                return public(v3_result(library.save_candidate(raw, canonical, p, name=body.name)))
            if p.get("origin") in {"edited_unrated", "dsp_generated_unrated"}:
                return public(v3_result(library.save_dsp(signal.wave, asset_id="edit-" + signal.wave.canonical_sha256[:24],
                                                        name=body.name, provenance=p)))
            with NamedTemporaryFile(dir=studio().root, suffix=".wav", delete=False) as handle:
                path = Path(handle.name)
            try:
                write_float_wav(path, signal.wave)
                return public(v3_result(library.import_asset(path, name=body.name, strict=True)))
            finally:
                path.unlink(missing_ok=True)

    def wav_response(signal):
        return Response(studio().export(signal), media_type="audio/wav",
                        headers={"Content-Disposition": f'attachment; filename="haptic-{signal.wave.canonical_sha256[:12]}.wav"',
                                 "X-Canonical-SHA256": signal.wave.canonical_sha256})

    def signal_view(signal, view, start, end, bins, text):
        wave = signal.wave
        if view == "export":
            return wav_response(signal)
        if view == "waveform":
            return previews.waveform(wave, start, end, bins)
        if view == "spectrum":
            return previews.spectrum(wave)
        if view == "spectrogram":
            return previews.spectrogram(wave)
        if view == "envelope":
            props = previews.analysis(wave)
            return {"rms_relative": props["envelope_rms"], "step_s": props["envelope_step_s"], "events": props["events"]}
        if view == "metadata":
            return public({"id": signal.id, "canonical_sha256": wave.canonical_sha256, "frames": wave.n_samples,
                           "sample_rate_hz": 8000, "provenance": signal.provenance})
        if view == "analysis":
            return previews.analysis(wave)
        with studio().library_lock, studio().library() as library:
            if view == "describe":
                return public(v3_result(library.describe_haptic(wave)))
            if view == "similar":
                return public(v3_result(library.retrieve_haptic(wave)) or [])
            if view == "semantic":
                return public(library.semantic_similarity(text, wave))
        raise HTTPException(404, "Unknown signal view.")

    @app.get("/api/sessions/{session}/signals/{token_id}/{view}")
    def signal(session: str, token_id: str, view: str, start: float = Query(0, ge=0),
               end: float | None = Query(None, gt=0), bins: int = Query(640, ge=16, le=2048),
               text: str = Query("", max_length=512)):
        return signal_view(studio().signal(session, token_id), view, start, end, bins, text)

    @app.get("/api/sessions/{session}/jobs/{job}/candidates/{ordinal}/{view}")
    def job_signal(session: str, job: str, ordinal: int, view: str, start: float = Query(0, ge=0),
                   end: float | None = Query(None, gt=0), bins: int = Query(640, ge=16, le=2048),
                   text: str = Query("", max_length=512)):
        return signal_view(studio().candidate(session, job, ordinal), view, start, end, bins, text)

    @app.get("/api/library/{asset}/signal/{view}")
    def library_signal(asset: str, view: str, start: float = Query(0, ge=0),
                       end: float | None = Query(None, gt=0), bins: int = Query(640, ge=16, le=2048),
                       text: str = Query("", max_length=512)):
        with library_for(asset) as library:
            row = v3_result(library.get_asset(asset))
            if view == "export" and row["source"] == "hapticcap-audit":
                raise PermissionError("HapticCap Local export is restricted")
            loaded = asset_signal(library, asset)
        return signal_view(loaded, view, start, end, bins, text)

    @app.get("/api/demos")
    def demos():
        return studio().demos.list()

    @app.get("/api/demos/{key}")
    def open_demo(key: str):
        return public(studio().demos.session(key))

    @app.get("/api/demos/{key}/signals/{token_id}/{view}")
    def demo_signal(key: str, token_id: str, view: str, start: float = Query(0, ge=0),
                    end: float | None = Query(None, gt=0), bins: int = Query(640, ge=16, le=2048),
                    text: str = Query("", max_length=512)):
        if view == "export" and key in {"C", "D"}:
            raise PermissionError("Saved model candidate redistribution is unverified")
        return signal_view(studio().demos.signal(key, token_id), view, start, end, bins, text)

    @app.get("/api/experience/{key}/signal/{view}")
    def experience_signal(key: str, view: str, bins: int = Query(640, ge=16, le=2048)):
        return signal_view(preset(key), view, 0, None, bins, "")

    def playback_source(handle, exporting=False):
        # Match the same immutable identities used by the Studio analysis and export routes.
        ref = handle.ref
        id_part = r"([a-zA-Z0-9_.-]{1,100})"
        session_signal = re.fullmatch(rf"/api/sessions/{id_part}/signals/{id_part}", ref)
        job_signal_ref = re.fullmatch(rf"/api/sessions/{id_part}/jobs/{id_part}/candidates/(\d{{1,4}})", ref)
        asset_ref = re.fullmatch(rf"/api/library/{id_part}/signal", ref)
        demo_ref = re.fullmatch(rf"/api/demos/{id_part}/signals/{id_part}", ref)
        experience_ref = re.fullmatch(rf"/api/experience/{id_part}/signal", ref)
        if session_signal:
            loaded = studio().signal(*session_signal.groups())
        elif job_signal_ref:
            session_id, job, ordinal = job_signal_ref.groups()
            loaded = studio().candidate(session_id, job, int(ordinal))
        elif asset_ref:
            key = asset_ref[1]
            with library_for(key) as library:
                row = v3_result(library.get_asset(key))
                if exporting and row["source"] == "hapticcap-audit":
                    raise PermissionError("HapticCap Local export is restricted")
                loaded = asset_signal(library, key)
        elif demo_ref:
            if exporting and demo_ref[1] in {"C", "D"}:
                raise PermissionError("Saved model candidate redistribution is unverified")
            loaded = studio().demos.signal(*demo_ref.groups())
        elif experience_ref:
            loaded = preset(experience_ref[1])
        else:
            raise ValueError("Device source must be a registered Studio signal handle")
        if handle.canonical_sha256 and handle.canonical_sha256 != loaded.wave.canonical_sha256:
            raise RuntimeError("Selected signal canonical identity changed. Reload its preview before playing.")
        return loaded

    @app.post("/api/sessions/{session}/handoff", status_code=201)
    def signal_handoff(session: str, body: SignalHandoff):
        if body.canonical_sha256 is None:
            raise ValueError("A canonical SHA-256 is required for project handoff")
        signal = playback_source(body, exporting=True)
        return public(studio().handoff(session, signal, body.ref, select=body.select))

    @app.get("/api/devices")
    def devices():
        if simulation_only:
            return [{"device_id": SIM_ID, "device_type": "simulated", "device_name": "Simulated DualSense",
                     "simulated": True, "formats": {"int16": True, "float32": True}}]
        return studio().device.enumerate_devices()

    @app.get("/api/device")
    def device():
        return studio().device.status()

    @app.get("/api/device/capabilities")
    def capabilities():
        return studio().device.capabilities()

    @app.get("/api/device/diagnostics")
    def diagnostics():
        if simulation_only:
            return {"host_apis": [], "endpoints": [], "hardware_verified": False,
                    "hid_initialization": "Simulation-only Studio"}
        return studio().device.diagnostics()

    @app.post("/api/device/connect")
    def device_connect(body: DeviceConnect):
        if simulation_only and body.device_id != SIM_ID:
            raise PermissionError("Simulation-only Studio is active")
        return studio().device.connect(**body.model_dump())

    @app.post("/api/device/disconnect")
    def device_disconnect():
        return studio().device.disconnect()

    @app.post("/api/device/gain")
    def device_gain(body: DeviceGain):
        return studio().device.set_gain(body.gain)

    @app.post("/api/device/prepare")
    def device_prepare(body: DeviceRender):
        source = playback_source(body.source)
        right = playback_source(body.right) if body.right else None
        rendered = studio().device.prepare_signal(source, Recipe(**body.recipe.model_dump()), right)
        return {"record": rendered.record, "preview": rendered.preview()}

    @app.post("/api/device/export")
    def device_export(body: DeviceRender):
        source = playback_source(body.source, exporting=True)
        right = playback_source(body.right, exporting=True) if body.right else None
        rendered = studio().device.prepare_signal(source, Recipe(**body.recipe.model_dump()), right)
        output = BytesIO()
        with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
            for name, signal in [("canonical.wav", source), ("right-canonical.wav", right)]:
                if signal is not None:
                    with NamedTemporaryFile(suffix=".wav", delete_on_close=False) as temp:
                        write_float_wav(Path(temp.name), signal.wave)
                        bundle.writestr(name, Path(temp.name).read_bytes())
            bundle.writestr("dualsense-quad-pcm16.wav", rendered.wav())
            bundle.writestr("left-pcm16.wav", rendered.wav("left"))
            bundle.writestr("right-pcm16.wav", rendered.wav("right"))
            bundle.writestr("render.json", json.dumps({
                **rendered.record, "pcm16_wav_sha256": sha256(rendered.wav()).hexdigest()
            }, indent=2))
        return Response(output.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="hapticgpt-device-render.zip"'})

    @app.get("/api/device/playback")
    def playback():
        return studio().device.get_playback_status()

    @app.post("/api/device/probe")
    def calibration(pattern: str, hz: int, seconds: float, gain: float, side: str):
        if simulation_only:
            raise PermissionError("Calibration is unavailable in Simulation-only Studio")
        from hapticgpt_devices.calibration import probe
        adapter = studio().device
        ticket = adapter.request_ticket()
        return adapter.play(ticket=ticket, **probe(pattern, hz, seconds, gain, side, adapter.sample_format))

    @app.post("/api/device/note")
    def owner_note(body: dict):
        import json
        from uuid import UUID
        key = UUID(body.get("id","")).hex
        folder = studio().root / "device_logs"
        if not (folder / (key+".json")).exists():
            raise ValueError("No finished USB playback record")
        with (folder / (key+".notes.jsonl")).open("a", encoding="utf8") as f:
            f.write(json.dumps(str(body.get("note",""))[:1000])+"\n")
        return True

    @app.post("/api/device/play")
    def play(body: DevicePlay | Play):
        adapter = studio().device
        ticket = adapter.request_ticket()
        if isinstance(body, Play):
            if not adapter.status()["connected"]:
                return adapter.status()
            return adapter.play(studio().signal(body.session, body.signal), body.gain, ticket=ticket)
        return adapter.play(playback_source(body.source), recipe=Recipe(**body.recipe.model_dump()),
                            right=playback_source(body.right) if body.right else None,
                            second=playback_source(body.second) if body.second else None,
                            gap=body.gap, loops=body.loops, ticket=ticket)

    @app.post("/api/device/stop")
    def stop():
        adapter = studio().device
        result = adapter.stop()
        return {**result, "label": adapter.status()["label"], "connected": adapter.status()["connected"]}

    @app.post("/api/device/simulate")
    def device_simulate(body: DeviceSimulation):
        return studio().device.simulate(body.event)


    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="studio-assets")

    @app.get("/")
    def index():
        if not (dist / "index.html").is_file():
            return JSONResponse({"detail": "Build the Studio frontend before opening this URL."}, status_code=503)
        return FileResponse(dist / "index.html", headers={"Content-Security-Policy":
                            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                            "media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"})

    return app


def from_environment(*, startup_preload=True):
    return create_app(workspace=os.getenv("HAPTICGPT_STUDIO_WORKSPACE"),
                      config=os.getenv("HAPTICGPT_STUDIO_CONFIG"), demo_root=os.getenv("HAPTICGPT_STUDIO_DEMOS"),
                      port=int(os.getenv("HAPTICGPT_STUDIO_PORT", "8765")),
                      dev_port=int(os.environ["HAPTICGPT_STUDIO_DEV_PORT"]) if "HAPTICGPT_STUDIO_DEV_PORT" in os.environ else None,
                      local_control=True, startup_preload=startup_preload,
                      simulation_only=os.getenv("HAPTICGPT_STUDIO_SIMULATION_ONLY") == "1")
