# Research Mode

Research uses separate environments and previously frozen experiments. Start here only for reproducing or extending the evaluation. Team Preview supplies CLI source and versioned configs. The project owner retains the complete V1 and V2 history, protocols, formal predictions and original lock files at `v0.6.0-phase4b` and `v1.0.0-phase7b`. Obtain an authorized maintainer snapshot for exact historical reproduction and restricted checkpoint access.

From the repository root, create the dedicated data environment. The following `--help` commands describe the inputs for each entry point without opening any labels.

```powershell
python -m venv .venv-data
$data = '.\.venv-data\Scripts\python.exe'
& $data -m pip install -r envs/data-windows.txt
& $data -m pip check
$env:PYTHONPATH = 'src'
& $data -m hapticgpt audit-data --help
& $data -m hapticgpt make-splits --help
& $data -m hapticgpt make-pairs --help
& $data -m hapticgpt train-reward --help
& $data -m hapticgpt predict-audio --help
& $data -m hapticgpt evaluate-audio --help
```

1. **Pin sources and review permissions.** The three dataset options are `esc50`, `sound2hap`, and `hapticgen` in `scripts/fetch_phase1.py`. Download authorized resources into `data/raw/`. Check metadata, waveform and revision fingerprints against `configs/data/phase1-lock.json`. [Source and license details](THIRD_PARTY_NOTICES.md)
2. **Audit, group and split.** Use `audit-data`, `make-splits`, then `make-pairs`. Preserve original split hashes when replicating. Audit pair, duration, provenance and duplicate leakage by recording/content before creating any pairs or augmentation. Audio separates ESC-50 recording groups. Text uses normalized prompts and preserves observed provenance. Review overlaps against historical test sets before declaring a new independent test.
3. **Train and validate only when authorized.** Use `configs/reward/phase3.json` for audio, and inspect `configs/reward/phase5-text.json` and `configs/reward/phase6.json` for text. Set up independent environments from the pinned `envs/` locks. Pass the frozen split and lock into `train-reward` for V1 and use the frozen V2 maintainer protocol for text training. Compare only Train/Validation for development. Keep historical artifacts untouched and record seed, config hash, input/weight fingerprints, metrics and resource information in a separate run.
4. **Reproduce formal results only with the corresponding authorization.** In the authorized maintainer snapshot, use `configs/evaluation/audio-v1-frozen.json` with `predict-audio` on unlabeled candidates. `evaluate-audio` requires the separately approved labels and prediction SHA-256. The V2 text workflow requires the owner’s Phase 7A/7B lock and authorization. Use `scripts/preflight_phase7b.py --help` to inspect the preflight. Historical test scores and labels cannot enter new model tuning. If permission, frozen assets or upstream terms are missing, record the blocking input in the run notes.

The project's published summary showed insufficient evidence of reward improvements on its limited frozen evaluations. Reward values in Studio help compare candidates, while perceptual validation remains separate. Phase 16 ran no training.
