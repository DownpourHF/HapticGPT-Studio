# HapticGPT V2 · Windows Team Preview 2

`v2.0.0-team-preview.2` is the AIR5212 public preview. It updates the documentation and distribution notices for public access and retains the Windows onboarding and bilingual Studio guides. The team's source has no general open-source license. The core Studio is the same as in Team Preview 1. [Licenses and attribution](THIRD_PARTY_NOTICES.md)

- **Quick Demo** runs the procedural sample library, offline Agent, waveform editing and device Simulation on Windows with 64-bit Python 3.13. The first setup downloads pinned Python packages. The Windows ZIP includes the built frontend.
- **Full Studio** supports HapticGen text generation, Sound2Hap audio generation, the team's Haptic Reward Model and optional online planning. Each model worker and its weights are prepared independently. DualSense is optional.
- **Research Mode** exposes the source interfaces and selected model and data fingerprints. The distribution omits research datasets, trained checkpoint files, local caches and internal research history.

Use the attached `HapticGPT-Team-Preview-Windows.zip`, verify it against `SHA256SUMS.txt`, and follow [Quick Demo](QUICKSTART.md). Research checkpoint access and dataset authorization are documented in the [research guide](RESEARCH_GUIDE.md). Phase 16 checks use software and Simulation. The full-model paths were previously exercised locally in Phase 15. Second-machine setup, fresh model installs, broad semantic evaluation and physical acceptance remain open.
