"""Windows PortAudio binding with explicit endpoint identity and four-channel routing."""
from contextlib import contextmanager
import ctypes as C
from hashlib import sha256
import re
import struct
import sys

from .render import RATE

SONY_USB = re.compile(r"^USB\\VID_054C&PID_0CE6(?:&[^\\]+)?\\", re.I)
QUAD_MASK = 0x33


@contextmanager
def com():
    ole = C.WinDLL("ole32")
    # FastAPI and watchdog threads may call the PortAudio WASAPI extension.
    ole.CoInitializeEx.argtypes = [C.c_void_p, C.c_ulong]
    ole.CoInitializeEx.restype = C.c_long
    ole.CoUninitialize.argtypes = []
    ole.CoUninitialize.restype = None
    result = ole.CoInitializeEx(None, 0)
    if result not in (0, 1, -2147417850):  # RPC_E_CHANGED_MODE means COM is already initialized
        raise RuntimeError(f"COM initialization failed ({result:#x})")
    try:
        yield
    finally:
        if result in (0, 1):
            ole.CoUninitialize()


class WindowsIdentity:
    def __init__(self, sdk):
        dll = C.CDLL(sdk._libname)
        self.imm = dll.PaWasapi_GetIMMDevice
        self.imm.argtypes = [C.c_int, C.POINTER(C.c_void_p)]
        self.mix = dll.PaWasapi_GetDeviceMixFormat
        self.mix.argtypes = [C.c_void_p, C.c_uint, C.c_int]
        self.free = C.WinDLL("ole32").CoTaskMemFree
        self.free.argtypes = [C.c_void_p]
        self.free.restype = None
        cfg = C.WinDLL("cfgmgr32")
        self.locate = cfg.CM_Locate_DevNodeW
        self.locate.argtypes = [C.POINTER(C.c_uint), C.c_wchar_p, C.c_ulong]
        self.parent = cfg.CM_Get_Parent
        self.parent.argtypes = [C.POINTER(C.c_uint), C.c_uint, C.c_ulong]
        self.pnp_id = cfg.CM_Get_Device_IDW
        self.pnp_id.argtypes = [C.c_uint, C.c_wchar_p, C.c_ulong, C.c_ulong]

    def endpoint(self, index):
        with com():
            imm = C.c_void_p()
            if self.imm(index, C.byref(imm)) != 0 or not imm:
                raise RuntimeError("WASAPI did not return an IMMDevice")
            # IMMDevice has IUnknown (3 methods), Activate, OpenPropertyStore, GetId.
            vtable = C.cast(imm, C.POINTER(C.POINTER(C.c_void_p)))[0]
            get_id = C.WINFUNCTYPE(C.c_long, C.c_void_p, C.POINTER(C.c_void_p))(vtable[5])
            value = C.c_void_p()
            if get_id(imm, C.byref(value)) != 0 or not value:
                raise RuntimeError("IMMDevice.GetId failed")
            try:
                return C.wstring_at(value)
            finally:
                self.free(value)

    def sony_usb(self, endpoint):
        node = C.c_uint()
        if self.locate(C.byref(node), "SWD\\MMDEVAPI\\" + endpoint, 0):
            return False
        buffer = C.create_unicode_buffer(1024)
        for _ in range(16):
            if not self.pnp_id(node, buffer, len(buffer), 0) and SONY_USB.match(buffer.value):
                return True
            if self.parent(C.byref(node), node, 0):
                return False
        return False

    def mix_format(self, index):
        data = C.create_string_buffer(64)
        size = self.mix(data, len(data), index)
        if size < 16:
            raise RuntimeError(f"Cannot read WASAPI mix format ({size})")
        tag, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", data)
        mask = struct.unpack_from("<I", data, 20)[0] if tag == 0xfffe and size >= 40 else None
        subtype = struct.unpack_from("<I", data, 24)[0] if mask is not None else tag
        return {"channels": channels, "rate": rate, "bits": bits, "channel_mask": mask, "subformat": subtype}


class Wasapi:
    def __init__(self):
        self.sd = None
        self.identity = None

    def load(self):
        if sys.platform != "win32":
            raise RuntimeError("DualSense WASAPI requires Windows")
        if self.sd is None:
            try:
                import sounddevice as sd
                identity = WindowsIdentity(sd)
            except (ImportError, OSError, AttributeError) as error:
                raise RuntimeError(f"PortAudio WASAPI identity support unavailable: {error}") from error
            self.sd, self.identity = sd, identity
        return self.sd

    def settings(self, exclusive):
        return self.sd.WasapiSettings(exclusive=exclusive, auto_convert=False, explicit_sample_format=True)

    def options(self, index, dtype, exclusive):
        return dict(device=index, samplerate=RATE, channels=4, dtype=dtype, extra_settings=self.settings(exclusive))

    def enumerate(self, *, refresh=False):
        sdk = self.load()
        try:
            if refresh:
                # PortAudio's device table is a snapshot. Reset only with no open stream.
                sdk._terminate()
                sdk._initialize()
            hosts = sdk.query_hostapis()
            endpoints = sdk.query_devices()
        except sdk.PortAudioError as error:
            raise RuntimeError(f"WASAPI enumeration failed: {error}") from error
        devices = []
        for index, info in enumerate(endpoints):
            if "WASAPI" not in hosts[info["hostapi"]]["name"].upper() or not info["max_output_channels"]:
                continue
            row = {"index": index, "name": info["name"], "channels": info["max_output_channels"],
                   "default_rate": info["default_samplerate"], "device_id": None,
                   "sony_usb": False, "mix": None, "formats": {}, "warnings": []}
            try:
                endpoint = self.identity.endpoint(index)
                row["device_id"] = "wasapi-" + sha256(endpoint.casefold().encode()).hexdigest()[:24]
                row["sony_usb"] = self.identity.sony_usb(endpoint)
                row["mix"] = self.identity.mix_format(index)
                if row["sony_usb"]:
                    self.probe(row)
            except (RuntimeError, OSError, sdk.PortAudioError) as error:
                row["warnings"].append(str(error))
            devices.append(row)
        return {"host_apis": [h["name"] for h in hosts], "endpoints": devices,
                "sounddevice": sdk.__version__, "portaudio": sdk.get_portaudio_version()[1]}

    def probe(self, row):
        mix = row["mix"]
        if row["channels"] < 4:
            row["warnings"].append("Four output channels unavailable. Check Windows Quadraphonic configuration.")
            return
        for exclusive in (False, True):
            mode = "exclusive" if exclusive else "shared"
            for dtype in ("int16", "float32"):
                key = f"{mode}/{dtype}"
                if not exclusive and (mix["channels"], mix["rate"], mix["channel_mask"]) != (4, RATE, QUAD_MASK):
                    row["formats"][key] = "Shared mode requires a 48 kHz quadraphonic FL/FR/BL/BR mix"
                    continue
                try:
                    self.sd.check_output_settings(**self.options(row["index"], dtype, exclusive))
                    row["formats"][key] = "supported"
                except self.sd.PortAudioError as error:
                    row["formats"][key] = str(error)

    def resolve(self, device_id, dtype, exclusive, *, refresh=True):
        rows = self.enumerate(refresh=refresh)["endpoints"]
        row = next((item for item in rows if item["device_id"] == device_id and item["sony_usb"]), None)
        if row is None:
            raise RuntimeError("Selected Sony DualSense USB endpoint is unavailable")
        key = ("exclusive" if exclusive else "shared") + "/" + dtype
        if row["formats"].get(key) != "supported":
            raise RuntimeError(row["formats"].get(key) or "; ".join(row["warnings"]) or "Unsupported four-channel format")
        return row

    def still_present(self, row):
        endpoint = self.identity.endpoint(row["index"])
        key = "wasapi-" + sha256(endpoint.casefold().encode()).hexdigest()[:24]
        return key == row["device_id"] and self.identity.sony_usb(endpoint)

    def open(self, row, dtype, exclusive, callback, finished):
        return self.sd.OutputStream(**self.options(row["index"], dtype, exclusive),
                                    callback=callback, finished_callback=finished,
                                    latency="low", blocksize=0, dither_off=True)
