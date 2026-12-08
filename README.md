[简体中文](README_CN.md)

# HapticGPT V2

**AI Haptic Design Studio · AIR5212 public preview**

Design vibration effects for game events, interactive feedback and audio cues. Work from a prompt, a WAV file or a procedural recipe. Compare candidate waveforms, adjust the selected signal and preview how it maps to device output.

![HapticGPT Studio showing a procedural candidate, waveform and signal checks](assets/team-preview/offline-design.png)

## What you can do

| Feature | Team Preview support |
| --- | --- |
| **Text-to-Haptics** | Generate waveform candidates with upstream HapticGen after installing its local worker. English model prompts, with optional Chinese or mixed-language conversion through a configured provider. |
| **Audio-to-Haptics** | Generate vibration from WAV with upstream Sound2Hap after installing the CPU worker. The Quick Demo can attach a synthetic audio example. |
| **Haptic Reward Model** | Compare candidates with the team's trained scorer when authorized checkpoints are installed. DSP measurements and constraint checks are available in Quick Demo. |
| **AI Haptic Agent** | Design and refine effects with the local Rule Planner or an optional online planner. Review a plan, inspect tool feedback and return to earlier signal versions. |
| **Haptic Signal Visualization and Editing** | Inspect waveform and spectrum, edit gain and envelopes, compose clips, and export supported signals. |
| **DualSense Output** | Preview device commands in Simulation. The optional Windows USB DualSense route uses the controller's audio endpoint. |
| **Multilingual Interface** | English, Simplified Chinese and bilingual labels in the same Studio. |

```mermaid
flowchart LR
  Text[Text] --> HapticGen[HapticGen]
  WAV[WAV] --> Sound2Hap[Sound2Hap]
  HapticGen --> Candidates[Candidates and Reward scores]
  Sound2Hap --> Candidates
  Candidates --> Studio[Studio waveform and DSP editor]
  Agent[Agent and procedural DSP] --> Studio
  Studio --> Output[Export, Simulation or DualSense]
```

## Get started

1. Open **Releases**, choose **HapticGPT V2 Team Preview 2**, and download `HapticGPT-Team-Preview-Windows.zip` and `SHA256SUMS.txt`. Verify the ZIP before extracting it. Install 64-bit Python 3.13 on Windows. The included frontend runs in a modern browser.
2. Double-click `Setup_HapticGPT.bat`. When it finishes, double-click `Launch_HapticGPT.vbs` to open the Studio.
3. Choose **Saved Demos → Dragon Landing** to view a procedural sample, or start with the [Quick Demo walkthrough](QUICKSTART.md). Close the background service with `Stop_HapticGPT.vbs`.

| Mode | What you need |
| --- | --- |
| **Quick Demo** | Windows x64, Python 3.13, browser and internet for setup. CPU is sufficient. |
| **Full Studio** | Separate model workers, pinned weights and optional LLM credentials. Sound2Hap has a CPU route. CUDA text generation requires a compatible NVIDIA setup. DualSense is optional. [Install Full Studio](INSTALLATION.md) |
| **Research Mode** | Separate research environment and authorized frozen assets. [Reproduce the experiments](RESEARCH_GUIDE.md) |

[Studio home](assets/team-preview/studio-home.png) · [Text input](assets/team-preview/text-generation.png) · [Synthetic WAV example](assets/team-preview/audio-generation.png)

## Credits and status

HapticGen and Sound2Hap provide upstream generation. The AIR5212 team built the Studio workflow, DSP and editing tools, Agent integration, preference ranking and evaluation, provenance tracking, and device output integration. [Upstream research, licenses and attribution](THIRD_PARTY_NOTICES.md) · [Team contributions](CONTRIBUTING.md)

Quick Demo uses procedural signals and synthetic audio. Neural generation and learned ranking require the optional assets. Reward scores are engineering guidance. Phase 16 covers single-machine Windows software checks. Fresh Full Studio setup on a second machine and physical DualSense acceptance remain open. [Release notes](RELEASE_NOTES.md) · [Troubleshooting](TROUBLESHOOTING.md)

This AIR5212 course project is available for public viewing and preview downloads. The team retains copyright in its source and grants no general open-source license. GitHub's platform terms and the separately identified upstream and asset licenses apply to their respective material. [License and attribution details](THIRD_PARTY_NOTICES.md)
