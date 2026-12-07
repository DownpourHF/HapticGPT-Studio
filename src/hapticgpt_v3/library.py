"""SQLite metadata with immutable local RAW/Canonical WAV pairs."""

import json
import os
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from hapticgpt.signals import CANONICAL_RATE, MAX_WAV_BYTES, Waveform, decode, write_float_wav

from .analysis import MeasurementDescriber, analyze
from .ingest import inspect_wave
from .standard import AUTHOR, LICENSE, RECIPE_VERSION, STANDARD_RECIPES, render

SCHEMA_VERSION = 1
SOURCES = ("built-in", "hapticcap-audit", "my-library")
ASSET_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}", re.ASCII)
WAVE_PATH = re.compile(r"waves/[a-f0-9]{32}/(?:raw|canonical)\.wav", re.ASCII)
AUDIT_REVISION = "d5e2bf428649d9783c78246bd2707e5134715841"
AUDIT_LICENSE = "local_course_audit_only_pending_upstream_rights_clarification"


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def safe_relative(root: Path, value: str) -> Path:
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValueError("WAV reference must be a safe relative path")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("WAV reference must be a safe relative path")
    path = root.joinpath(*parts)
    if path.resolve() != path:
        raise ValueError("relative file reference traverses a link")
    return path


def validate_id(asset_id: str) -> str:
    if not isinstance(asset_id, str) or not ASSET_ID.fullmatch(asset_id):
        raise ValueError("asset ID must have 1–80 lowercase ASCII letters, digits, underscores or hyphens")
    return asset_id


def copy_wav(source: Path, destination: Path) -> None:
    if not source.is_file() or source.suffix.casefold() != ".wav":
        raise ValueError(f"expected an existing WAV file: {source.name}")
    with source.open("rb") as stream:
        data = stream.read(MAX_WAV_BYTES + 1)
    if len(data) > MAX_WAV_BYTES:
        raise ValueError("WAV exceeds the 64 MiB input limit")
    destination.write_bytes(data)


def _metadata(name: str, description: str, category: str, tags: list[str] | tuple[str, ...]) -> dict:
    if not isinstance(name, str) or not name.strip() or len(name) > 160:
        raise ValueError("name must have 1–160 characters")
    if not isinstance(description, str) or len(description) > 4000:
        raise ValueError("description must have at most 4,000 characters")
    if not isinstance(category, str) or not ASSET_ID.fullmatch(category):
        raise ValueError("category must be a lowercase ASCII identifier")
    if (not isinstance(tags, (tuple, list)) or len(tags) > 32
            or any(not isinstance(tag, str) or not tag.strip() or len(tag) > 100 for tag in tags)):
        raise ValueError("tags must be a sequence of at most 32 nonempty strings of up to 100 characters")
    return {"name": name.strip(), "description": description.strip(), "category": category,
            "tags": list(dict.fromkeys(tag.strip() for tag in tags))}


def _sync_file(path: Path) -> None:
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def read_canonical(path: Path) -> tuple[Waveform, str]:
    decoded = decode(path)
    if (decoded.sample_rate_hz, decoded.channels, decoded.encoding) != (CANONICAL_RATE, 1, "pcm_f32le"):
        raise ValueError("stored canonical WAV is not 8 kHz mono Float32")
    return Waveform(decoded.samples), decoded.raw_sha256


class LibraryStore:
    def __init__(self, root: Path, *, audit: bool = False):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.waves = safe_relative(self.root, "waves")
        self.waves.mkdir(exist_ok=True)
        self.database = safe_relative(self.root, "library.sqlite3")
        self.db = sqlite3.connect(self.database, isolation_level=None)
        try:
            with self._transaction():
                version = self.db.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    self.db.execute("CREATE TABLE library_settings (scope TEXT NOT NULL)")
                    self.db.execute("INSERT INTO library_settings VALUES (?)", ("audit" if audit else "studio",))
                    self.db.execute("""CREATE TABLE assets (
                        asset_id TEXT PRIMARY KEY, raw_sha256 TEXT NOT NULL UNIQUE,
                        canonical_sha256 TEXT NOT NULL UNIQUE, record_json TEXT NOT NULL)""")
                    self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                elif version != SCHEMA_VERSION:
                    raise ValueError(f"unsupported library schema version {version}")
                self.scope = self.db.execute("SELECT scope FROM library_settings").fetchone()[0]
                if audit and self.scope != "audit":
                    raise ValueError("HapticCap audit requires a separate audit library root")
        except BaseException:
            self.close()
            raise
        self.revision = 0

    @contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def close(self) -> None:
        self.db.close()

    @property
    def version(self) -> tuple[int, int]:
        return self.revision, self.db.execute("PRAGMA data_version").fetchone()[0]

    def list_assets(self) -> list[dict]:
        rows = self.db.execute("SELECT record_json FROM assets ORDER BY asset_id")
        return [json.loads(row[0]) for row in rows]

    def get_asset(self, asset_id: str) -> dict:
        row = self.db.execute("SELECT record_json FROM assets WHERE asset_id = ?", (validate_id(asset_id),)).fetchone()
        if row is None:
            raise KeyError(f"asset not found: {asset_id}")
        return json.loads(row[0])

    def asset_path(self, asset: dict, kind: str) -> Path:
        if kind not in {"raw", "canonical"}:
            raise ValueError("wave kind must be raw or canonical")
        value = asset[f"{kind}_wav_path"]
        if not WAVE_PATH.fullmatch(value) or not value.endswith(f"/{kind}.wav"):
            raise ValueError("invalid stored WAV reference")
        return safe_relative(self.root, value)

    def _install(self, stage: Path, asset: dict) -> tuple[dict, bool]:
        token = uuid4().hex
        final = self.waves / token
        asset.update(raw_wav_path=f"waves/{token}/raw.wav", canonical_wav_path=f"waves/{token}/canonical.wav")
        for wav_file in (stage / "raw.wav", stage / "canonical.wav"):
            _sync_file(wav_file)
        published = False
        try:
            with self._transaction():
                duplicate = self.db.execute(
                    "SELECT record_json FROM assets WHERE raw_sha256 = ? OR canonical_sha256 = ? ORDER BY asset_id",
                    (asset["raw_sha256"], asset["canonical_sha256"]),
                ).fetchone()
                try:
                    existing = self.get_asset(asset["asset_id"])
                except KeyError:
                    existing = None
                if existing and existing["canonical_sha256"] != asset["canonical_sha256"]:
                    raise FileExistsError(f"asset ID is already used by a different waveform: {asset['asset_id']}")
                if duplicate:
                    return json.loads(duplicate[0]), False
                payload = json.dumps(asset, ensure_ascii=False, allow_nan=False)
                stage.rename(final)
                published = True
                self.db.execute("INSERT INTO assets VALUES (?, ?, ?, ?)", (
                    asset["asset_id"], asset["raw_sha256"], asset["canonical_sha256"], payload))
        except BaseException:
            if published:
                shutil.rmtree(final)
            raise
        self.revision += 1
        return json.loads(payload), True

    def _import(self, path: Path | Waveform, *, asset_id: str, source: str, metadata: dict,
                license: str, author: str, strict: bool = False, provenance: dict | None = None,
                canonical_path: Path | None = None) -> tuple[dict, bool]:
        validate_id(asset_id)
        provenance = provenance or {}
        with TemporaryDirectory(prefix=".stage-", dir=self.root) as temporary:
            stage = Path(temporary) / "pair"
            stage.mkdir()
            raw = stage / "raw.wav"
            if isinstance(path, Waveform):
                write_float_wav(raw, path)
            else:
                copy_wav(Path(path), raw)
            wave, identity = inspect_wave(raw, strict=strict)
            if provenance.get("raw_sha256", identity["raw_sha256"]) != identity["raw_sha256"]:
                raise ValueError(f"raw WAV hash mismatch for {asset_id}")
            canonical = stage / "canonical.wav"
            if canonical_path is None:
                canonical_file_digest = write_float_wav(canonical, wave)
            else:
                copy_wav(canonical_path, canonical)
                wave, canonical_file_digest = read_canonical(canonical)
                if provenance.get("canonical_wav_sha256") != canonical_file_digest:
                    raise ValueError(f"candidate canonical WAV file hash mismatch for {asset_id}")
            canonical_hash = wave.canonical_sha256
            if provenance.get("canonical_sha256", canonical_hash) != canonical_hash:
                raise ValueError(f"canonical signal hash mismatch for {asset_id}")
            identity["canonical_sha256"] = canonical_hash
            properties = analyze(wave)
            if properties["status"] != "ok":
                raise ValueError(f"no effective vibration in asset {asset_id}")
            history = list(provenance.get("processing_history", []))
            if canonical_path is None:
                history.append({"operation": "canonicalize_v3", **identity})
            else:
                identity["ingest_only_profile"] = identity.pop("processing_profile")
                identity["processing_profile"] = {"id": "reuse_verified_candidate_canonical"}
                history.append({"operation": "reuse_verified_candidate_canonical", "canonical_sha256": canonical_hash,
                                "canonical_wav_sha256": canonical_file_digest})
            measured = MeasurementDescriber().describe(properties)
            descriptions = [{"source": "measured_description", "language": lang, "text": value,
                             "human_annotation": False} for lang, value in measured.items()]
            if metadata["description"]:
                descriptions.append({"source": "authored_description", "text": metadata["description"],
                                     "human_annotation": False})
            descriptions.extend(provenance.get("human_captions", []))
            return self._install(stage, {
                **metadata, **identity, "asset_id": asset_id, "source": source, "license": license,
                "author": author, "schema_version": SCHEMA_VERSION, "canonical_wav_sha256": canonical_file_digest,
                "duration_s": properties["duration_s"], "peak_relative": properties["peak_relative"],
                "rms_relative": properties["rms_relative"], "dominant_hz": properties["dominant_hz"],
                "signal_analysis": properties, "measured_description": measured,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "generator_id": provenance.get("generator_id"), "seed": provenance.get("seed"),
                "processing_history": history, "descriptions": descriptions, "provenance": provenance,
                "has_human_annotation": any(item["human_annotation"] for item in descriptions),
                "ai_generated": provenance.get("origin") == "generated_unrated",
                "program_generated": source == "built-in", "allow_distribution": source == "built-in",
            })

    def import_asset(self, path: Path, *, asset_id: str | None = None, name: str | None = None,
                     description: str = "", category: str = "custom", tags=(), strict: bool = False,
                     author: str = "local user", license: str = "unverified-user-content") -> tuple[dict, bool]:
        path = Path(path)
        return self._import(path, asset_id=uuid4().hex if asset_id is None else asset_id, source="my-library",
                            metadata=_metadata(path.stem if name is None else name, description, category, tags),
                            author=author, license=license, strict=strict,
                            provenance={"origin": "user_import", "source_file_name": path.name})

    def save_candidate(self, raw: Path, canonical: Path, candidate: dict, *, name: str,
                       asset_id: str | None = None, category: str = "custom", tags=()) -> tuple[dict, bool]:
        candidate_id = candidate.get("candidate_id", candidate.get("id"))
        if candidate.get("origin") != "generated_unrated" or not candidate_id:
            raise ValueError("expected an identified generated_unrated candidate")
        for key in ("raw_sha256", "canonical_sha256", "canonical_wav_sha256"):
            if not re.fullmatch(r"[a-f0-9]{64}", candidate.get(key) or ""):
                raise ValueError(f"candidate requires a valid {key}")
        fields = ("request_id", "ordinal", "generator_id", "generator_revision", "weight_sha256", "seed",
                  "origin", "input_sha256", "raw_sha256", "canonical_sha256", "canonical_wav_sha256")
        provenance = {key: candidate[key] for key in fields if key in candidate}
        provenance["candidate_id"] = candidate_id
        provenance["processing_history"] = [{"operation": "upstream_generation",
                                             "profile": candidate.get("processing_profile", candidate.get("processing"))}]
        return self._import(raw, asset_id=asset_id if asset_id is not None else uuid4().hex,
                            source="my-library", metadata=_metadata(name, "", category, tags),
                            author=provenance.get("generator_id", "upstream generator"),
                            license="generated-output-rights-unverified", strict=True,
                            provenance=provenance, canonical_path=canonical)

    def save_dsp(self, wave: Waveform, *, asset_id: str, name: str, provenance: dict) -> tuple[dict, bool]:
        if self.scope != "studio" or provenance.get("origin") not in {"edited_unrated", "dsp_generated_unrated"}:
            raise ValueError("expected an unrated DSP result for the Studio library")
        if provenance.get("canonical_sha256") != wave.canonical_sha256 or not provenance.get("processing_history"):
            raise ValueError("DSP result requires matching canonical identity and history")
        return self._import(wave, asset_id=asset_id, source="my-library",
                            metadata=_metadata(name, "", "custom", []), author="HapticGPT DSP",
                            license="derived-output-rights-unverified", strict=True, provenance=provenance)

    def seed_standard(self) -> list[tuple[dict, bool]]:
        if self.scope != "studio":
            raise PermissionError("standard assets belong to a studio library")
        inserted = []
        existing_ids = {asset["asset_id"]: asset for asset in self.list_assets()}
        for item in STANDARD_RECIPES:
            asset_id = item["asset_id"]
            parameters = item["parameters"]
            if asset_id in existing_ids:
                existing = existing_ids[asset_id]
                serialized = json.loads(json.dumps(parameters))
                if existing["source"] != "built-in" or existing["provenance"].get("parameters") != serialized:
                    raise FileExistsError(f"standard asset ID or recipe conflict: {asset_id}")
                inserted.append((existing, False))
                continue
            provenance = {"origin": "project_dsp", "generator_id": RECIPE_VERSION, "seed": parameters["seed"],
                          "parameters": parameters, "human_perception_verified": False,
                          "group_id": f"dsp/{item['category']}",
                          "processing_history": [{"operation": "render_dsp", "version": RECIPE_VERSION,
                                                  "parameters": parameters}]}
            metadata = _metadata(item["name"], item["description"], item["category"], item["tags"])
            record, created = self._import(render(parameters), asset_id=asset_id, source="built-in",
                                           metadata=metadata, author=AUTHOR, license=LICENSE, provenance=provenance)
            if record["asset_id"] != asset_id or record["source"] != "built-in":
                raise ValueError(f"standard DSP duplicate waveform: {asset_id} and {record['asset_id']}")
            inserted.append((record, created))
        return inserted

    def import_audit_item(self, item: dict, manifest_dir: Path) -> tuple[dict, bool]:
        if self.scope != "audit":
            raise PermissionError("HapticCap audit assets require an independent audit library")
        if (item.get("source") != "HapticCap" or item.get("license_status") != AUDIT_LICENSE
                or item.get("source_revision") != AUDIT_REVISION):
            raise ValueError("expected the fixed Phase 8A local-audit manifest")
        name = item["asset_id"]
        captions = item.get("captions", [])
        caption_link = item.get("caption_link", "unverified")
        if captions and caption_link != "exact_wave_and_caption_in_training_prefix":
            raise ValueError(f"unverified caption link for {name}: {caption_link}")
        provenance = {"origin": "phase8a_audit", "source_revision": AUDIT_REVISION,
                      "upstream_asset_id": name, "raw_sha256": item["expected_raw_sha256"],
                      "caption_link": caption_link, "study_id": item.get("study_id"), "group_id": f"hapticcap/{name}",
                      "human_captions": [{**entry, "source": "human_caption", "human_annotation": True}
                                         for entry in captions]}
        return self._import(safe_relative(manifest_dir.resolve(), item["wav_path"]), asset_id=name.lower(),
                            source="hapticcap-audit", metadata=_metadata(name, "", "custom", []),
                            author="HapticCap upstream and original contributors", license=AUDIT_LICENSE,
                            provenance=provenance)

    def update_asset(self, asset_id: str, **changes) -> dict:
        editable = ("name", "description", "category", "tags")
        if set(changes) - set(editable):
            raise ValueError("only name, description, category and tags can be changed")
        with self._transaction():
            asset = self.get_asset(asset_id)
            if asset["source"] != "my-library":
                raise PermissionError("only My Library assets can be edited")
            current = {key: asset[key] for key in editable}
            asset.update(_metadata(**(current | changes)))
            asset["descriptions"] = [entry for entry in asset["descriptions"]
                                     if entry["source"] != "authored_description"]
            if asset["description"]:
                asset["descriptions"].append({"source": "authored_description", "text": asset["description"],
                                              "human_annotation": False})
            self.db.execute("UPDATE assets SET record_json = ? WHERE asset_id = ?",
                            (json.dumps(asset, ensure_ascii=False, allow_nan=False), asset_id))
        self.revision += 1
        return asset

    def delete_user_asset(self, asset_id: str) -> dict:
        with self._transaction():
            asset = self.get_asset(asset_id)
            if asset["source"] != "my-library":
                raise PermissionError("only My Library assets can be deleted")
            paths = [self.asset_path(asset, kind) for kind in ("raw", "canonical")]
            self.db.execute("DELETE FROM assets WHERE asset_id = ?", (asset_id,))
        self.revision += 1
        warnings = []
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                warnings.append(f"unreferenced file {path.name} could not be removed: {type(error).__name__}")
        if not warnings:
            try:
                paths[0].parent.rmdir()
            except OSError as error:
                warnings.append(f"unreferenced directory could not be removed: {type(error).__name__}")
        return {"deleted": asset_id, "warnings": warnings}

    def read_wave(self, asset_id: str) -> Waveform:
        with self._transaction():
            asset = self.get_asset(asset_id)
            wave, file_digest = read_canonical(self.asset_path(asset, "canonical"))
            if file_digest != asset["canonical_wav_sha256"] or wave.canonical_sha256 != asset["canonical_sha256"]:
                raise ValueError(f"stored canonical hash mismatch for {asset_id}")
            return wave

    def export(self, asset_id: str, destination: Path, kind: str) -> dict:
        destination = Path(destination)
        if destination.suffix.casefold() != ".wav":
            raise ValueError("export destination must have a .wav suffix")
        resolved = destination.resolve()
        if self.root == resolved or self.root in resolved.parents:
            raise ValueError("export destination must be outside the managed library")
        with self._transaction():
            asset = self.get_asset(asset_id)
            if asset["source"] == "hapticcap-audit":
                raise PermissionError("HapticCap audit media are restricted to the local audit library")
            path = self.asset_path(asset, kind)
            with path.open("rb") as stream:
                payload = stream.read(MAX_WAV_BYTES + 1)
            digest = sha256(payload).hexdigest()
            key = "raw_sha256" if kind == "raw" else "canonical_wav_sha256"
            if len(payload) > MAX_WAV_BYTES or digest != asset[key]:
                raise ValueError(f"stored {kind} WAV hash mismatch for {asset_id}")
            # Use an exclusive same-volume publish of the complete file.
            with TemporaryDirectory(prefix=".hapticgpt-export-", dir=destination.parent) as temporary:
                staged = Path(temporary) / "wave"
                staged.write_bytes(payload)
                _sync_file(staged)
                if os.name == "nt":
                    staged.rename(destination)
                else:
                    destination.hardlink_to(staged)
        return {"kind": kind, "path": str(destination), "wav_sha256": digest, "bytes": len(payload),
                "allow_distribution": asset["allow_distribution"]}
