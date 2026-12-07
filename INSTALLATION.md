# Full Studio installation

Complete [Quick Demo](QUICKSTART.md) first. The Studio host and each model worker use separate Python environments. The Windows ZIP comes with the built frontend. For source builds use Node.js 22.12+ (supported 22.x) or a compatible newer Node, and the locked npm build. Phase 16 used Node 24.22.3 and npm 11.6.2.

```powershell
node --version
npm --version
npm --prefix studio ci --no-audit --no-fund
npm --prefix studio run build
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\probe_team_preview.ps1
```

Use 64-bit Python 3.13 for Studio, the Sound2Hap CPU worker and the current CUDA and Reward workers. Use 64-bit Python 3.9 for the historical HapticGen CPU environment. The Quick Demo works with CPU and a modern browser such as Edge. The CUDA paths use a compatible NVIDIA GPU and driver for their locked PyTorch build. In Phase 15, text generation used about 8.5 GiB of total GPU memory at observed peaks, including other programs. The runtime also checks currently free memory. Git and `curl.exe` are used for upstream source setup and verified downloads. FFmpeg/ffprobe are optional for research or media diagnostics. Studio accepts WAV. The setup entry requests no driver or system policy changes.

## Sound2Hap · Audio-to-Haptics on CPU

Review the sources and terms in [third-party notices](THIRD_PARTY_NOTICES.md). The two Sound2Hap checkpoint files total about 246 MB, and EnCodec adds about 93 MB. Source archives may be larger. Download only for your own authorized use. The downloaders verify pinned SHA-256 values and reuse matching files.

```powershell
python -m venv .venv-sound2hap
& .\.venv-sound2hap\Scripts\python.exe -m pip install -r envs/sound2hap-windows-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
& .\.venv-sound2hap\Scripts\python.exe -m pip check
New-Item -ItemType Directory -Force third_party
$sound = 'third_party/Sound2Hap-b37ee9752c1758a29f31bb29aece1e4f0eba1cf8'
$codec = 'third_party/encodec-0e2d0aed29362c8e8f52494baf3e6f99056b214f'
```

Obtain the two pinned source archives named in [third-party notices](THIRD_PARTY_NOTICES.md) and extract them to `$sound` and `$codec`. In the project directory run the following once on the original copies. Apply only to unpatched upstream folders. The Studio worker checks the relevant source fingerprints before loading checkpoints.

```powershell
git apply --unidiff-zero --directory=$codec patches/encodec-parametrizations.patch
git apply --unidiff-zero --directory=$sound patches/sound2hap-actual-rate.patch
python scripts/fetch_smoke_weights.py --model sound2hap
```

## HapticGen · Text-to-Haptics

The pinned HapticGen source is MIT and the two published weight files total about 3.91 GB under CC BY-NC 4.0. The pinned Apache-2.0 T5-large weights add about 2.95 GB plus tokenizers. Allow room for dependencies and temporary download segments. Review [the notices and pinned source](THIRD_PARTY_NOTICES.md) before downloading.

For the CPU reference environment, set `$python39` to your Python 3.9 executable and unpack the pinned source into `third_party/HapticGen-e865b7bf580281c622a4d17b77111396ad4e2f2b`. Apply the local T5 patch once to the original source. Use the downloadable checkpoint verifier for both HapticGen and T5. Rerun the same command after a network or checksum error and retain verified parts.

```powershell
& $python39 -m venv .venv-hapticgen
& .\.venv-hapticgen\Scripts\python.exe -m pip install pip==26.0.1
& .\.venv-hapticgen\Scripts\python.exe -m pip install -r envs/hapticgen-windows-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
& .\.venv-hapticgen\Scripts\python.exe -m pip check
$textSrc = 'third_party/HapticGen-e865b7bf580281c622a4d17b77111396ad4e2f2b'
git apply --directory=$textSrc patches/hapticgen-smoke-local-t5.patch
python scripts/fetch_smoke_weights.py --model hapticgen
python scripts/fetch_smoke_ranges.py hapticgen
python scripts/fetch_smoke_ranges.py t5
```

For the Phase 15 CUDA route, use the same patched frozen source and verified weights. Set up the CUDA worker below. Keep `configs/studio/hapticgen-gpu-lock.json` as the runtime reference. Compare the generated source lock with it before loading. Use the built-in CPU route if CUDA readiness fails.

```powershell
python -m venv .venv-hapticgen-gpu
& .\.venv-hapticgen-gpu\Scripts\python.exe -m pip install -r envs/hapticgen-phase9a-gpu-windows.txt
& .\.venv-hapticgen-gpu\Scripts\python.exe -m pip check
$env:PYTHONPATH = 'src'
python scripts/prepare_phase9a_gpu.py --source $textSrc --output third_party/phase9a-hapticgen-sdpa --lock runs/gpu-source-lock.json
Get-FileHash runs/gpu-source-lock.json,configs/studio/hapticgen-gpu-lock.json
```

## Reward Model, optional LLM and DualSense

- **Reward.** Install `envs/reward-phase6-windows-cu130.txt` in a dedicated `.venv-reward6` and run its `python -m pip check`. The maintainer controls checkpoint access. `configs/studio/phase9a.json` points to the runtime manifests with checkpoint paths and SHA-256 values. Keep companion feature/scaler files with the authorized checkpoints. With missing checkpoints, inspect candidates and physical metrics with the Reward status shown as unavailable. [Research guide](RESEARCH_GUIDE.md)
- **Online Agent.** To enable this, copy `.env.example` to `.env` and enter your own approved endpoint, model and credentials. Select the online provider in Settings. Otherwise the local Rule Planner and manually entered English model prompts remain available. Never share `.env`.
- **DualSense.** Experience Lab offers the Simulation device and an optional Windows USB audio endpoint route. Connect and select the physical device only when ready. Simulation and waveform inspection remain available without hardware. Phase 16 exercised Simulation.

After setup, restart Studio and check individual readiness in Settings. In Full Studio, try an English prompt on the text page and the synthetic input from **Use demo audio** on the audio page. Phase 15 exercised CUDA HapticGen, CPU Sound2Hap and the local frozen Reward worker. Individual worker setup on a fresh computer is pending. [Troubleshooting](TROUBLESHOOTING.md)
