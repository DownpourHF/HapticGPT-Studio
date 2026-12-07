# Team contribution

Create a short-lived branch from `main`, for example `codex/fix-setup-message`, and open a pull request. Describe the user-facing change, the verification run and any known limits. Keep generated payloads, logs, credentials, environments, models, private workspace files and datasets out of Git. Use synthetic input for shared reproducers.

The AIR5212 team owns the Studio integration, Agent and tool orchestration, DSP, candidate ranking/reward training and evaluation, provenance, and device adapter work. Keep upstream model attribution with integration changes. Preserve the approved frozen research protocol, input hashes and original source evidence in the maintainer repository. [Third-party notices](THIRD_PARTY_NOTICES.md) · [Research guide](RESEARCH_GUIDE.md)

For onboarding changes, rerun Setup and Launch from an extracted Windows ZIP and check Stop. Record which models and devices were actually used. Use a new prerelease version for updates and attach the ZIP plus checksum files to its GitHub Release after owner review.
