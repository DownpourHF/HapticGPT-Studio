"""Single-owner playback state machine for simulation and USB WASAPI."""
from dataclasses import dataclass
from threading import Event, RLock, Thread
from time import monotonic
from uuid import uuid4

from .render import MAX_GAIN, MAX_SECONDS, RATE, Recipe, bounded, render
from .wasapi import Wasapi

SIM_ID = "simulation"
HARDWARE_PENDING = "Hardware verification pending"
SIMULATION_LABEL = "Simulation Mode — No Physical Haptic Output"


@dataclass
class Clip:
    start: int
    rendered: object
    preview: dict


class Playback:
    def __init__(self, playback_id, clips, gap, loops, now):
        self.id, self.clips, self.gap, self.loops = playback_id, clips, gap, loops
        self.cycle_frames = clips[-1].start + len(clips[-1].rendered.data)
        self.frames = self.cycle_frames * loops
        self.position = 0
        self.started = now
        self.error = None
        self.cancelled = False
        self.finished = Event()
        self.stream = None
        self.timeline = {}

    def fill(self, output):
        end = min(self.position + len(output), self.frames)
        cursor = self.position
        while cursor < end:
            offset = cursor % self.cycle_frames
            cycle_end = min(end, cursor + self.cycle_frames - offset)
            for clip in self.clips:
                data = clip.rendered.data
                a = max(clip.start, offset)
                b = min(clip.start + len(data), offset + cycle_end - cursor)
                if a < b:
                    out_start = cursor - self.position + a - offset
                    output[out_start:out_start + b - a] = data[a - clip.start:b - clip.start]
            cursor = cycle_end
        self.position = end

    def current(self):
        position = self.position % self.cycle_frames if self.position < self.frames else self.cycle_frames
        for index, clip in enumerate(self.clips):
            offset = position - clip.start
            duration = len(clip.rendered.data)
            if 0 <= offset < duration:
                rms = clip.preview["rms"]
                return index, offset, rms[min(len(rms) - 1, offset * len(rms) // duration)]
        return None, 0, [0., 0.]


class DisconnectedDevice:
    def status(self):
        return {"status": "unavailable", "connected": False, "label": "Not Connected"}

    def capabilities(self):
        return {**self.status(), "adapter": None, "output_units": None, "gain_range": [0, 1]}

    def play(self, signal, gain):
        return self.status()

    def stop(self):
        return self.status()


class DeviceAdapter:
    def __init__(self, *, clock=monotonic, wasapi=None):
        self.clock = clock
        self.wasapi = wasapi or Wasapi()
        self.lock = RLock()
        self.device_id = None
        self.endpoint = None
        self.exclusive = False
        self.sample_format = "int16"
        self.gain = .2
        self.state = "disconnected"
        self.playback = None
        self.active_id = None
        self.error = None
        self.closed = False
        self.revision = 0

    def diagnostics(self):
        with self.lock:
            try:
                stream_open = self.playback is not None and self.playback.stream is not None
                result = self.wasapi.enumerate(refresh=not stream_open)
            except (RuntimeError, OSError) as error:
                result = {"host_apis": [], "endpoints": [], "error": str(error)}
            return {**result, "hardware_verified": False, "hid_initialization": "Pending physical test. No HID reports are sent."}

    def enumerate_devices(self):
        diagnostic = self.diagnostics()
        rows = [{"device_id": SIM_ID, "device_type": "simulated", "device_name": "Simulated DualSense",
                 "detected": True, "ready": True, "simulated": True}]
        for row in diagnostic["endpoints"]:
            if row["sony_usb"]:
                rows.append({"device_id": row["device_id"], "device_type": "dualsense-usb",
                             "device_name": row["name"], "detected": True, "simulated": False,
                             "ready": False, "formats": row["formats"], "warnings": row["warnings"]})
        return rows

    def connect(self, device_id, *, exclusive=False, sample_format="int16"):
        Recipe(sample_format=sample_format)
        with self.lock:
            if self.closed:
                raise RuntimeError("Device adapter is closed")
            self.disconnect()
            if device_id != SIM_ID:
                try:
                    self.endpoint = self.wasapi.resolve(device_id, sample_format, exclusive)
                except (RuntimeError, OSError) as error:
                    self._terminate("failed", str(error))
                    raise RuntimeError(str(error)) from error
            self.device_id, self.exclusive, self.sample_format = device_id, exclusive, sample_format
            self.state, self.error = "ready", None
            return self.status()

    def disconnect(self):
        with self.lock:
            self._terminate("disconnected")
            self.device_id, self.endpoint = None, None
            return self.status()

    def status(self):
        with self.lock:
            self._advance()
            if self.endpoint is not None and self.state not in ("playing", "preparing"):
                try:
                    present = self.wasapi.still_present(self.endpoint)
                except (RuntimeError, OSError):
                    present = False
                if not present:
                    self.device_id, self.endpoint = None, None
                    self._terminate("disconnected", "Selected DualSense USB endpoint is unavailable")
            connected = self.device_id is not None
            sim = self.device_id == SIM_ID
            label = SIMULATION_LABEL if sim else ("DualSense USB · " + HARDWARE_PENDING if connected
                                                   else "Not Connected")
            return {"status": self.state if connected or self.state == "failed" else "unavailable",
                    "label": label, "device_id": self.device_id, "device_type": (
                        "simulated" if sim else "dualsense-usb" if connected else "disconnected"),
                    "device_name": self.endpoint["name"] if self.endpoint else "Simulated DualSense" if sim else "Not Connected",
                    "transport": "software" if sim else "usb" if connected else None,
                    "connected": connected, "detected": connected, "simulated": sim,
                    "ready": connected and self.state in ("ready", "playing", "stopped", "completed"),
                    "hardware_verified": False, "master_gain": self.gain,
                    "sample_format": self.sample_format, "stream_mode": "exclusive" if self.exclusive else "shared",
                    "error": self.error, "warnings": [SIMULATION_LABEL if sim else HARDWARE_PENDING]}

    get_status = status

    def capabilities(self):
        status = self.status()
        connected = status["connected"]
        return {**status, "adapter": status["device_type"] if connected else None,
                "playback_method": ("simulation clock" if status["simulated"] else "WASAPI") if connected else None,
                "output_units": "digital full scale" if connected else None, "gain_range": [0, MAX_GAIN],
                "supported_sample_rates": [RATE] if connected else [], "supported_channels": [4] if connected else [],
                "supported_sample_formats": [self.sample_format] if connected else [],
                "amplitude_control": connected, "frequency_control_method": "PCM waveform" if connected else None,
                "independent_left_right": connected, "maximum_duration": MAX_SECONDS}

    get_capabilities = capabilities

    def set_gain(self, gain):
        bounded(gain, 0, MAX_GAIN, "master gain")
        with self.lock:
            self.gain = gain
            if gain == 0 and self.state in ("preparing", "playing"):
                self._terminate("stopped")
            return self.status()

    def prepare_signal(self, signal, recipe=None, right=None):
        return render(signal, recipe or Recipe(master_gain=self.gain), right)

    def request_ticket(self):
        with self.lock:
            return self.revision

    def play(self, signal, gain=None, *, recipe=None, right=None, second=None, gap=.35, loops=1, ticket=None):
        if type(loops) is not int or not 1 <= loops <= 3:
            raise ValueError("Loop count must be between 1 and 3")
        bounded(gap, 0, 3, "A/B gap")
        with self.lock:
            if self.closed or self.device_id is None:
                raise RuntimeError("Connect an explicit device or Simulation Mode before playback")
            if ticket is not None and ticket != self.revision:
                raise RuntimeError("Playback request was cancelled or replaced")
            recipe = recipe or Recipe(master_gain=self.gain if gain is None else gain, sample_format=self.sample_format)
            if recipe.sample_format != self.sample_format:
                raise ValueError("Recipe sample format differs from connected device")
            self._terminate("preparing")
            self.playback = None
            playback_id = self.active_id = uuid4().hex
        try:
            first = render(signal, recipe, right, playback_id=playback_id)
            clips = [Clip(0, first, first.preview())]
            if second is not None:
                if right is not None:
                    raise ValueError("Sequential A/B uses a single track per candidate")
                other = render(second, recipe, playback_id=playback_id)
                clips.append(Clip(len(first.data) + round(RATE * gap), other, other.preview()))
            playback = Playback(playback_id, clips, gap if second is not None else 0, loops, self.clock())
            if playback.frames > RATE * MAX_SECONDS:
                raise ValueError("Total playback including loops and A/B gap exceeds 10 seconds")
            with self.lock:
                if self.active_id != playback_id:
                    raise RuntimeError("Playback preparation was cancelled or replaced")
                playback.simulated = self.device_id == SIM_ID
                playback.device_id = self.device_id
                playback.stream_mode = "exclusive" if self.exclusive else "shared"
                self.playback, self.state = playback, "ready"
                if self.device_id != SIM_ID:
                    self._start_stream(playback)
                playback.started = self.clock()
                self.state = "playing"
                return self.get_playback_status()
        except Exception as error:
            with self.lock:
                if self.active_id == playback_id:
                    self._terminate("failed", str(error))
            if isinstance(error, (ValueError, RuntimeError)):
                raise
            raise RuntimeError(f"WASAPI playback failed: {error}") from error

    def _start_stream(self, playback):
        row = self.wasapi.resolve(self.device_id, self.sample_format, self.exclusive)
        sdk = self.wasapi.sd

        def callback(output, frames, time, flags):
            output.fill(0)
            if playback.cancelled:
                raise sdk.CallbackAbort
            if flags.output_underflow:
                playback.error = "WASAPI output buffer underflow"
                raise sdk.CallbackAbort
            try:
                playback.fill(output)
                if "first_fill" not in playback.timeline:
                    playback.timeline["first_fill"] = monotonic()
            except Exception as error:
                playback.error = f"Cannot submit device buffer: {error}"
                raise sdk.CallbackAbort from error
            if playback.position >= playback.frames:
                raise sdk.CallbackStop

        self.endpoint = row
        playback.timeline["opening"] = monotonic()
        playback.stream = self.wasapi.open(row, self.sample_format, self.exclusive, callback, playback.finished.set)
        playback.timeline["opened"] = monotonic()
        playback.stream.start()
        Thread(target=self._watch, args=(playback,), name="haptic-wasapi-watch", daemon=True).start()

    def _watch(self, playback):
        while not playback.finished.wait(.05):
            with self.lock:
                if self.active_id != playback.id:
                    return
                self._advance()
                if self.active_id != playback.id:
                    return
        with self.lock:
            if self.active_id == playback.id:
                self._advance()

    def _advance(self):
        if self.state != "playing" or self.playback is None:
            return
        playback = self.playback
        elapsed = self.clock() - playback.started
        if self.device_id == SIM_ID:
            playback.position = min(playback.frames, max(0, int(elapsed * RATE)))
            if playback.position == playback.frames:
                self._terminate("completed")
            return
        try:
            present = self.wasapi.still_present(self.endpoint)
            stream_active = playback.stream.active
        except (RuntimeError, OSError, self.wasapi.sd.PortAudioError) as error:
            self._terminate("failed", f"WASAPI status: {error}")
            return
        if not present:
            self.device_id, self.endpoint = None, None
            self._terminate("disconnected", "DualSense USB disconnected")
        elif playback.error:
            self._terminate("failed", playback.error)
        elif playback.finished.is_set() and playback.position == playback.frames:
            self._terminate("completed")
        elif not stream_active and playback.position < playback.frames:
            self._terminate("failed", "WASAPI stream ended before playback completed")
        elif elapsed > playback.frames / RATE + 1:
            self._terminate("failed", "WASAPI playback timed out")

    def _terminate(self, state, error=None):
        if state != "completed":
            self.revision += 1
        self.active_id, self.state, self.error = None, state, error
        playback = self.playback
        if playback is None:
            return
        playback.cancelled = True
        playback.finished.set()
        if playback.stream is not None:
            playback.timeline["terminating"] = monotonic()
            stream = playback.stream
            playback.stream = None
            try:
                if state != "completed":
                    self.state = "stopping"
                    stream.abort()
                    self.state = state
            except Exception as exc:
                self.state, self.error = "failed", f"WASAPI abort failed: {exc}"
            finally:
                try:
                    stream.close()
                except Exception as exc:
                    self.state, self.error = "failed", f"WASAPI close failed: {exc}"
            playback.timeline["close_return"] = monotonic()
            folder = getattr(self, "audit_folder", None)
            if folder is not None:
                import json
                try:
                    folder.mkdir(exist_ok=True)
                    record = self.get_playback_status()
                    if record["status"] == "preparing":
                        # Preparing describes the incoming task, not the closed stream.
                        record["status"] = "replaced"
                    (folder / (playback.id+".json")).write_text(json.dumps(record), encoding="utf8")
                except OSError as exc:
                    self.error = f"Playback log unavailable: {exc}"

    def stop(self):
        with self.lock:
            self._advance()
            self._terminate("stopped" if self.device_id is not None else "disconnected")
            return self.get_playback_status()

    def get_playback_status(self):
        with self.lock:
            self._advance()
            playback = self.playback
            result = {"status": self.state, "error": self.error, "playback_id": None,
                      "frame": 0, "total_frames": 0, "position_s": 0, "duration_s": 0, "commanded_rms": [0., 0.]}
            if playback is None:
                return result
            index, clip_frame, rms = playback.current() if self.state == "playing" else (None, 0, [0., 0.])
            return {**result, "playback_id": playback.id, "timeline_s": playback.timeline.copy(), "frame": playback.position, "total_frames": playback.frames,
                    "position_s": playback.position / RATE, "duration_s": playback.frames / RATE,
                    "commanded_rms": rms, "clip_index": index, "clip_position_s": clip_frame / RATE,
                    "clips": [clip.rendered.record for clip in playback.clips], "gap_s": playback.gap, "loops": playback.loops,
                    "device_id": playback.device_id, "simulated": playback.simulated, "stream_mode": playback.stream_mode,
                    "progress_basis": "simulation_clock" if playback.simulated else "submitted_frames"}

    def simulate(self, event):
        with self.lock:
            if self.device_id != SIM_ID:
                raise RuntimeError("Connect the simulated device before injecting a condition")
            if event == "disconnect":
                self.disconnect()
            elif event in ("failure", "timeout"):
                self._terminate("failed", "Injected simulated " + event)
            else:
                raise ValueError("Unknown simulation condition")
            return self.get_playback_status()

    def close(self):
        with self.lock:
            self.closed = True
            self.disconnect()
