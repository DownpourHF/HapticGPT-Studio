"""Build a deterministic Windows ZIP from the Team Preview source allowlist."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
VERSION = "v2.0.0-team-preview.2"
NAME = "HapticGPT-Team-Preview-Windows.zip"
SOURCE = (
    ".env.example", ".gitattributes", ".gitignore", "pyproject.toml",
    "Setup_HapticGPT.bat", "setup_hapticgpt.ps1", "Launch_HapticGPT.vbs", "Stop_HapticGPT.vbs",
    "launch_hapticgpt.ps1", "stop_hapticgpt.ps1", "start_studio.ps1", "create_shortcuts.ps1",
    "README.md", "README_CN.md", "QUICKSTART.md", "INSTALLATION.md", "RESEARCH_GUIDE.md",
    "TROUBLESHOOTING.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "RELEASE_NOTES.md", "GITHUB_PUBLISHING.md",
    "V3_STANDARD_ASSET_LICENSE.md", "assets/HapticGPT.ico", "assets/team-preview/*.png",
    "assets/third-party/*.txt", "src/**/*.py", "src/hapticgpt/sound2hap-lock.json",
    "configs/**/*.json", "envs/*.txt", "patches/*.patch",
    "studio/index.html", "studio/package.json", "studio/package-lock.json", "studio/tsconfig.json",
    "studio/vite.config.mjs", "studio/src/**/*.ts", "studio/src/**/*.tsx", "studio/src/**/*.css",
    "scripts/build_team_preview.py", "scripts/audit_team_preview.py", "scripts/fetch_*.py",
    "scripts/prepare_phase9a_gpu.py", "scripts/check_audio_freeze.py", "scripts/preflight_phase7b.py",
    "scripts/export_phase7b.py", "scripts/check_text_baseline.py", "scripts/probe_team_preview.ps1",
)
FRONTEND = ("dist/index.html", "dist/assets/*.css", "dist/assets/*.js")
NPM_RUNTIME = ("lucide-react", "react", "react-dom", "scheduler")


def use_studio_reward_manifests(entries):
    """Keep checkpoint fingerprints and omit the historical fitted baselines."""
    runtime_name = "configs/studio/phase9a.json"
    runtime = json.loads(entries[runtime_name])
    for task in ("audio", "text"):
        key = f"{task}_reward"
        source = (ROOT / "configs/studio" / runtime[key]).resolve()
        frozen = json.loads(source.read_bytes())
        primary = frozen["primary_model"]
        if task == "audio":
            payload = {"primary_model": primary, "models": {primary: frozen["models"][primary]}}
        else:
            payload = {"primary_model": primary}
        runtime[key] = f"team-preview-{task}-reward.json"
        entries[f"configs/studio/{runtime[key]}"] = json_bytes(payload)
    entries[runtime_name] = json_bytes(runtime)
    for name in [name for name in entries if name.startswith("configs/evaluation/")]:
        del entries[name]


def json_bytes(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def collect(patterns, base=ROOT, prefix=""):
    entries = {}
    for pattern in patterns:
        files = [path for path in base.glob(pattern) if path.is_file()]
        if not files:
            raise FileNotFoundError(f"Missing package input: {pattern}")
        for path in files:
            if path.is_symlink() or not path.resolve().is_relative_to(base):
                raise ValueError(f"Invalid package input: {pattern}")
            entries[prefix + path.relative_to(base).as_posix()] = path.read_bytes()
    return entries


def write_zip(path, entries):
    temporary = path.with_suffix('.zip.part')
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=9) as package:
        for name, data in sorted(entries.items()):
            entry = ZipInfo(name, (2026, 12, 8, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            package.writestr(entry, data, ZIP_DEFLATED, 9)
    temporary.replace(path)


def verify(path):
    with ZipFile(path) as package:
        damaged = package.testzip()
        if damaged:
            raise ValueError(f"ZIP CRC failure: {damaged}")
        manifest = package.read("PACKAGE_MANIFEST.tsv").decode("utf-8").splitlines()[3:]
        expected = {}
        for row in manifest:
            digest, size, name = row.split("\t")
            expected[name] = (int(size), digest)
        if sorted(package.namelist()) != sorted([*expected, "PACKAGE_MANIFEST.tsv"]):
            raise ValueError("ZIP names differ from the manifest")
        for name, (size, digest) in expected.items():
            data = package.read(name)
            if len(data) != size or sha256(data).hexdigest() != digest:
                raise ValueError(f"ZIP hash or length mismatch: {name}")
        return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("review/team-preview-public"))
    parser.add_argument("--studio", type=Path, default=ROOT / "studio", help="Frontend source and build directory")
    parser.add_argument("--verify", type=Path, help="Verify an existing package without building it")
    args = parser.parse_args()
    if args.verify:
        print(f"Verified {verify(args.verify)} payload files")
        return

    studio = args.studio.resolve()
    entries = collect(SOURCE)
    use_studio_reward_manifests(entries)
    frontend_inputs = ("index.html", "package.json", "package-lock.json", "tsconfig.json", "vite.config.mjs",
                       "src/**/*.ts", "src/**/*.tsx", "src/**/*.css")
    if collect(frontend_inputs, studio) != collect(frontend_inputs, ROOT / "studio"):
        raise ValueError("Frontend build inputs differ from the packaged source")
    entries.update(collect(FRONTEND, studio, "studio/"))
    for package in NPM_RUNTIME:
        license_file = studio / "node_modules" / package / "LICENSE"
        entries[f"frontend-licenses/{package}.txt"] = license_file.read_bytes()
    rows = [f"# HapticGPT {VERSION}", "# This manifest enumerates the payload and excludes itself.",
            "SHA256\tBytes\tPath"]
    for name, data in sorted(entries.items()):
        rows.append(f"{sha256(data).hexdigest()}\t{len(data)}\t{name}")
    manifest = ('\n'.join(rows) + '\n').encode('utf-8')
    entries["PACKAGE_MANIFEST.tsv"] = manifest
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / NAME
    write_zip(path, entries)
    count = verify(path)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    (args.output / "PACKAGE_MANIFEST.tsv").write_bytes(manifest)
    (args.output / "SHA256SUMS.txt").write_text(f"{digest}  {NAME}\n", encoding="utf-8")
    print(f"{NAME}: {count} payload files, {path.stat().st_size} bytes, SHA-256 {digest}")


if __name__ == "__main__":
    main()
