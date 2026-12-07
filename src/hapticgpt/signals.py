"""WAV decoding and the canonical mono 8 kHz float32 vibration format."""

import math
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

CANONICAL_RATE = 8_000
MAX_WAV_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class DecodedWave:
    sample_rate_hz: int
    channels: int
    samples: tuple[float, ...]  # Interleaved in source channel order.
    raw_sha256: str
    encoding: str = "unknown"

    @property
    def n_frames(self) -> int:
        return len(self.samples) // self.channels


@dataclass(frozen=True)
class Waveform:
    samples: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.samples or any(not math.isfinite(x) or abs(x) > 1 for x in self.samples):
            raise ValueError("canonical waveform requires finite, nonempty samples in [-1, 1]")
        payload = struct.pack(f"<{len(self.samples)}f", *self.samples)
        object.__setattr__(self, "samples", tuple(x if x else 0.0 for (x,) in struct.iter_unpack("<f", payload)))

    @classmethod
    def from_samples(cls, samples: Iterable[float]) -> "Waveform":
        return cls(tuple(samples))

    @property
    def n_samples(self) -> int:
        return len(self.samples)

    @property
    def payload(self) -> bytes:
        return struct.pack(f"<{self.n_samples}f", *self.samples)

    @property
    def canonical_sha256(self) -> str:
        header = struct.pack("<IQ", CANONICAL_RATE, self.n_samples)
        return sha256(header + self.payload).hexdigest()


def decode(path: Path) -> DecodedWave:
    with path.open("rb") as stream:
        data = stream.read(MAX_WAV_BYTES + 1)
    if len(data) > MAX_WAV_BYTES:
        raise ValueError("WAV exceeds the 64 MiB input limit")
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("expected a little-endian RIFF/WAVE file")
    if struct.unpack_from("<I", data, 4)[0] != len(data) - 8:
        raise ValueError("RIFF size does not match the file size")

    chunks = {}
    offset = 12
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError("truncated WAV chunk header")
        name, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        end = start + size
        offset = end + (size % 2)
        if offset > len(data):
            raise ValueError(f"truncated WAV chunk {name!r}")
        if name in (b"fmt ", b"data"):
            if name in chunks:
                raise ValueError(f"duplicate WAV chunk {name!r}")
            chunks[name] = memoryview(data)[start:end]

    fmt = chunks.get(b"fmt ")
    payload = chunks.get(b"data")
    if fmt is None or len(fmt) < 16 or payload is None or not payload:
        raise ValueError("WAV requires a complete fmt chunk and nonempty data chunk")
    encoding, channels, rate, byte_rate, alignment, bits = struct.unpack_from("<HHIIHH", fmt)
    if encoding == 0xFFFE:
        if (
            len(fmt) < 40
            or struct.unpack_from("<H", fmt, 16)[0] < 22
            or struct.unpack_from("<H", fmt, 18)[0] != bits
            or fmt[26:40] != bytes.fromhex("000000001000800000aa00389b71")
        ):
            raise ValueError("unsupported WAVE_FORMAT_EXTENSIBLE subtype or precision")
        encoding = struct.unpack_from("<H", fmt, 24)[0]
    formats = {(1, 8): "<B", (1, 16): "<h", (3, 32): "<f"}
    sample_format = formats.get((encoding, bits))
    if sample_format is None:
        raise ValueError(f"unsupported WAV encoding {encoding}, {bits} bits")
    if (
        channels == 0 or rate == 0 or alignment != channels * (bits // 8)
        or byte_rate != rate * alignment or len(payload) % alignment
    ):
        raise ValueError("invalid WAV channel count, sample rate, or frame alignment")

    unpacked = struct.iter_unpack(sample_format, payload)
    if encoding == 3:
        samples = tuple(value for (value,) in unpacked)
        if any(not math.isfinite(value) for value in samples):
            raise ValueError("WAV contains non-finite float samples")
    elif bits == 8:
        samples = tuple((value - 128) / 128 for (value,) in unpacked)
    else:
        samples = tuple(value / 32768 for (value,) in unpacked)
    encoding_name = {(1, 8): "pcm_u8", (1, 16): "pcm_s16le", (3, 32): "pcm_f32le"}
    return DecodedWave(rate, channels, samples, sha256(data).hexdigest(), encoding_name[encoding, bits])


def to_canonical(raw: DecodedWave) -> tuple[Waveform, dict]:
    """Convert a raw waveform without per-candidate scaling or clipping."""
    if any(abs(value) > 1 for value in raw.samples):
        raise ValueError("raw samples exceed full scale; clipping and normalization are disabled")
    samples = raw.samples
    if raw.channels > 1:
        samples = tuple(
            math.fsum(samples[offset:offset + raw.channels]) / raw.channels
            for offset in range(0, len(samples), raw.channels)
        )
    resampling = None
    if raw.sample_rate_hz != CANONICAL_RATE:
        from scipy.signal import resample_poly

        divisor = math.gcd(raw.sample_rate_hz, CANONICAL_RATE)
        up, down = CANONICAL_RATE // divisor, raw.sample_rate_hz // divisor
        samples = resample_poly(samples, up, down, window=("kaiser", 5.0), padtype="constant")
        resampling = {"method": "scipy.signal.resample_poly", "up": up, "down": down,
                      "window": ["kaiser", 5.0], "padtype": "constant"}
    return Waveform.from_samples(samples), {
        "id": "raw_to_canonical_v1", "channel_mix": "mean" if raw.channels > 1 else "identity",
        "resampling": resampling, "clip": "reject_out_of_range", "normalization": "none",
    }


def write_float_wav(path: Path, wave: Waveform) -> str:
    payload = wave.payload
    fmt = struct.pack("<HHIIHHH", 3, 1, CANONICAL_RATE, CANONICAL_RATE * 4, 4, 32, 0)
    body = (
        b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
        + b"fact" + struct.pack("<II", 4, wave.n_samples)
        + b"data" + struct.pack("<I", len(payload)) + payload
    )
    raw = b"RIFF" + struct.pack("<I", len(body)) + body
    path.write_bytes(raw)
    return sha256(raw).hexdigest()
