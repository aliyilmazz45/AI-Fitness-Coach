# Development guide

## Current implementation

The current application is a pose-only desktop prototype. It has all 13 exercise choices but does not infer exercise classes, assess form, count repetitions or evaluate sitting posture yet. Ghost and ready/countdown transitions are documented targets rather than working features.

| Location | Responsibility |
|---|---|
| `src/ai_fitness_coach/capture/worker.py` | Background capture and pose inference, bounded latest-frame handoff, cleanup |
| `src/ai_fitness_coach/pose/landmarker.py` | One MediaPipe Tasks Full model, monotonically increasing video timestamps |
| `src/ai_fitness_coach/ui/` | Simple PySide6 interface and the 33-point skeleton renderer |
| `configs/exercises.json` | The 13 exercise IDs, variants and design-stage profiles |
| `configs/runtime.json` | Runtime candidates and planned Ghost/live-skeleton flow |
| `configs/posture.json` | Separate posture targets and timing design |
| `scripts/` | App launcher, model setup and local data-audit utilities |
| `tests/` | Rendering, quality-gate and asset-dependent integration checks |

Exercise thresholds are not calibrated. A configured target or profile is not proof of an implemented feature.

## Data and model contracts

- Preserve normalized image landmarks separately from estimated world landmarks. The pose representation is `(frames, 33, 4)` with x, y, z and visibility, plus validity/timestamp metadata where required.
- REHAB26 image x/y are pixels; they must not be treated as normalized image coordinates. World coordinates are monocular estimates, not guaranteed physical measurements.
- REHAB24 sensor joints are not directly interchangeable with MediaPipe's 33 joints. RGB re-extraction is planned.
- Seven good/bad labels are video-level supervision. REHAB labels apply to annotated repetition intervals. Do not manufacture detailed error labels or repetition ground truth.
- Keep the same participant, recording, synchronized views, augment families and duplicates in one split. Conflicting identical videos must not silently become training samples.
- The initial audit found cross-ID copies in Seven, unresolved REHAB24/26 participant overlap and possible leakage in the posture source's supplied splits. Final train/validation/test partitions are not ready.
- Fit normalization on training data only. Choose models on validation data; reserve final test data for final evaluation.

## Local dataset work

The app can run without exercise datasets. Data preparation requires separate authorized downloads; see [Data sources](DATA_SOURCES.md).

```powershell
Copy-Item configs/downloads.example.json configs/downloads.json
.\.venv\Scripts\python.exe -m pip install requests
```

Do not overwrite an existing local download manifest without inspecting it. The example contains public source URLs and no local export/verification state. Creating the manifest does not download anything. Inspect the downloader's help and disk budget before explicitly starting downloads:

```powershell
.\.venv\Scripts\python.exe scripts/download_datasets.py --help
```

The full local workflow also needs the listed source metadata and generated download/extraction manifests. Once those inputs exist, the audit utilities produce outputs under ignored `results/` and `data/` directories:

```powershell
.\.venv\Scripts\python.exe scripts/audit_training_data.py
.\.venv\Scripts\python.exe scripts/build_audited_candidates.py
.\.venv\Scripts\python.exe scripts/write_g4_report.py
```

The audit's video check probes the first, middle and last frame; it does not certify every frame. A small number of flagged clips were additionally fully decoded. Perceptual hash matches are review candidates rather than verified human identities or guaranteed duplicates. Quarantine manifests do not delete or relabel source files.

Some workspace tools, including `check_project.py`, inspect private planning/reference files and local datasets intentionally excluded from Git. They are workspace audits, not clean-clone CI requirements. The public test command is `python -m unittest discover -s tests -v` after runtime installation.

## Contribution and publication rules

Keep the UI simple. Do not reintroduce user-facing model-quality, resolution, smoothing or detailed face/hand switches. Preserve the original Pose33 face/hand rendering and current foot display; do not add an unvalidated ear offset.

Show honest implementation status and real measurements. Do not publish invented accuracy/FPS, sample-level reports, participant records, screenshots containing people, signed export links or credentials. Review the staged file list before every public commit. A private output does not become publishable merely because a script produced it.

No project code license has been selected yet. Dataset and third-party model terms remain separate from the source code.
