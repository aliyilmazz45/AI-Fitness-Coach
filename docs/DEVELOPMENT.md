# Development guide

## Frame-aligned pose-domain pilot

`scripts/run_pose_domain_pilot.py --mode control` re-extracts a bounded existing TRAIN RGB prefix from frame zero using the unchanged Full wrapper, then compares fixed native frames with the existing cache. `--mode paired` requires the official REHAB26 RGB archive/member before opening the selected TRAIN E13 legacy reference. `--mode preflight` only records plans/blockers. All modes keep domain/runtime approval false and never train or use a camera.

Verify with `python scripts/verify_pose_domain_pilot.py <control_summary> <blocked_paired_summary>`. `analysis/pose_domain.py` enforces exact frame IDs and world coordinates, reports common-observed normalized geometry/angles plus visibility, and returns null errors when no comparable support exists.

Control `20261210T044617_d7d6ba5e` passed25 checks and matched79 frames after259 sequential decoded frames. Target `20261210T044726_8f2b701f` stayed blocked without reading E13 coordinates. This is methodology evidence, not E13 domain or anatomical accuracy. See `docs/POSE_DOMAIN_PILOT.md` for paths, archive checksum and resume command. Do not rerun the control repeatedly as a substitute for obtaining the missing target data.

## Joint13 TRAIN-only recognition prototype and delivery status

`scripts/train_joint13_research.py` assembles only original TRAIN source recordings from three frozen source indices, with one recording-level recognition label and all form targets -1. It trains a fixed-epoch GRU without opening validation/test coordinate arrays or selecting by heldout metrics. `data/joint_research.py` enforces the unapproved research schema, all13 usable class coverage, source-domain metadata and no invented video-form labels. Potential cross-source identity pairs remain uncertainties, not asserted identities.

`inference/joint_research.py` is a separate research-only loader. It returns no form probabilities and exposes whether the predicted class has examples in the caller's domain. The E13/current-domain gap remains explicit. Old runtime and split approval gates reject this model. Verify with `python scripts/verify_joint13_research.py results/joint13_research/<run_id>/summary.json`.

Run `20261210T033322_e155ff83` trained one13-class prototype on863 source records (860 usable) and passed899 independent checks. It has no reported validation/test accuracy. `python scripts/report_project_status.py` emits an evidence inventory without inventing an overall completion percentage. See `docs/JOINT13_RESEARCH.md` and `docs/PROJECT_STATUS_20261210.md`.

## TRAIN-group form representation trial

`scripts/train_grouped_form_trial.py` compares form-only raw314 and invariant88 CNN inputs in seven original TRAIN source-person folds. It never opens external validation/test coordinates. Each fold fits its own scaler and runs a fixed 12 epochs without heldout epoch selection. Invariant features preserve missing masks and reset the first derivative inside every window.

Replay with `python scripts/verify_grouped_form_trial.py results/grouped_form_trial/<run_id>/summary.json`; export plots using `scripts/plot_grouped_form_trial.py` with the same argument. `inference/form_only.py` has a separate research-only schema with heldout-person exclusion checks; these checkpoints do not recognize exercises or activate runtime.

Run `20261210T025046_fafa77e8` completed 14 fits and 203 replay checks. Its geometry candidate failed the prespecified gate; no external validation or final all-TRAIN refit followed. See `docs/GROUPED_FORM_TRIAL.md` for pooled versus equal-person results and the small-group effect.

## REHAB24 source-form diagnosis

`scripts/diagnose_rehab24_form.py` uses the frozen `configs/rehab24_form_diagnostics.json` to replay selected checkpoints only on TRAIN coordinate arrays. Existing validation CSV/metadata is stratified without opening validation coordinates. It reports same-chain evidence, annotated-side evidence for E09/E11, source label ordering, train/generalization gaps and fixed TRAIN contact sheets. No fitting, relabeling or runtime activation occurs.

Replay independently with `python scripts/verify_rehab24_form_diagnostics.py results/rehab24_form_diagnostics/<run_id>/summary.json`. Run `20261209T180207_16da36c2` passed 103 checks including 330 error cells and both checkpoints on all 1,448 TRAIN references. See `docs/REHAB24_FORM_DIAGNOSTICS.md`. Any-side evidence is not annotated-active-side evidence, and neither automatically establishes full-form observability.

## Conditional REHAB24 core-view training

`scripts/train_rehab24_cores.py` validates the frozen D62 preparation and the separate `configs/rehab24_core_training.json` before opening train/validation coordinates. It reuses the existing bag architecture/dataset/loss with source-core-view labels, fits a unique-record TRAIN-only scaler, and compares GRU/CNN with inherited fixed settings. All 466 validation references stay in the denominator. Extra-person flags are retained and reported separately.

`inference/repetition_core.py` uses a new research-only checkpoint schema. Call `predict_core` only with the explicit `conditional_repetition_core_view` output unit and validated current RGB domain; empty evidence yields no prediction. This is neither exact-repetition nor live-frame inference. Old trainers/loaders remain unchanged.

Run verification: `python scripts/verify_rehab24_core_training.py results/rehab24_core_training/<run_id>/summary.json`. Export figures/subgroup CSV with `scripts/plot_rehab24_core_training.py` and the same argument. The first run `20261209T175118_a0799e64` completed 150 independent replay checks, but its form quality was insufficient for runtime activation. See `docs/REHAB24_CORE_TRAINING.md`; the next training task described in the older D62 section below is now historical.

## Conditional REHAB24 repetition interiors

`scripts/prepare_rehab24_cores.py` uses the frozen REHAB24 recognition index and existing RGB features to prepare a conditional repetition-core research index. All four zero/one-based, inclusive/half-open interpretations must be in bounds. Windows and their native velocity predecessors must lie inside their common interior. Raw boundaries, source labels, camera grouping and empty references remain intact. No new pose extraction, scaler fit or training occurs.

Verify with `python scripts/verify_rehab24_cores.py results/rehab24_repetition_cores/<run_id>/summary.json`. This independently reconstructs native support and windows from TRAIN/validation only. The `rehab24_core_index_v1` schema is rejected by existing bag trainers; a dedicated conditional-core training/checkpoint protocol remains the next task. Do not rename the schema or turn this into exact repetition-counting GT. See `docs/REHAB24_REPETITION_CORES.md` for source alignment and extra-person limits.

## Controlled observation-aware form training

`scripts/train_observed_form.py` runs the frozen two-arm protocol in `configs/observed_form_training.json`. It uses the existing Seven source-video index and identical window sampling in both arms; recognition pools all windows, while the treatment pools only stable-chain form evidence. Missing form evidence contributes no form loss and remains unknown in the full validation denominator. No frame/rep labels are derived from video labels.

`training/observed_form.py` and `inference/observed_form.py` are separate research paths. The new checkpoint schema cannot activate the old runtime loader. Automatic inference selects the observation profile from the predicted exercise. Replay a completed run with `python scripts/verify_observed_form.py results/observed_form_training/<run_id>/summary.json` in the PyTorch environment.

Run `20261209T172845_e04e0df4` reproduced the parent control weights bit for bit; the treatment was not adopted. See `docs/FORM_OBSERVATION_TRAINING.md` for full-denominator and matched-subset results. The 32 independent replay checks and 14 model tests do not replace the outstanding full13/live acceptance cases.

## Source and form-observation diagnostics

`scripts/diagnose_form_sources.py` audits training-source chain visibility, matched correct/incorrect videos sharing a source subject ID/exercise/view, and frozen error CSVs by view. It reads new coordinates and RGB examples from TRAIN only. Paired effects are descriptive; sampled video frames are not frame-form labels. Six fixed source pairs are rendered using existing native pose caches, without extracting new poses or changing labels.

`data/form_observation.py` measures one stable complete chain per existing window. Opposite partial chains do not form a complete window; bilateral profiles remain strict. `scripts/audit_form_windows.py` found that6,959 of19,549 generic recognition-quality training windows failed the diagnostic80% stable-chain observation criterion. Passing observation does not certify correct form or show that a video-level error is visible. This helper is not yet applied to the old trainer or live pipeline.

`scripts/verify_form_source_diagnostics.py <immutable-summary>` replays paired effects, reconstructs21 training-video visibility/window checks and verifies frozen prediction totals. The diagnostic does not fit models, tune thresholds, open final-test coordinates or activate runtime. The next source-unit form protocol must separate recognition inputs from observable form evidence while retaining all validation references and the source label unit.

## Geometry and form tolerance research

`scripts/review_geometry_form.py` applies the predeclared `configs/geometry_form.json` source-video protocol: masked joint/body geometry, annotation-free within-video phase quantiles, fixed per-exercise logistic baselines and five grouped TRAIN OOF folds. Scaling is fitted independently inside each fold; abstention thresholds are selected only from TRAIN OOF probabilities. `scripts/verify_geometry_form.py <immutable-summary>` replays35 fits, threshold selection and validation, and reconstructs14 real source-video descriptors. Models use private JSON coefficients rather than pickle. The geometry baseline is classical ML after pretrained pose, distinct from the project's temporal DL contribution.

The measured uncertainty band reduced false-correct decisions but lost most coverage and failed validation precision requirements. It was not activated. Correct-training angle distributions are descriptive source ranges, not certified biomechanical thresholds. `analysis/form_tolerance.py` also contains a separately tested causal persistence primitive; complete-video outputs are not frame evidence and cannot be wired into it as live predictions. Source-video model loading requires explicit research use, a supported exercise/domain and compatible geometry vectors. Existing recognition models, counters and runtime gates remain unchanged.

## Frozen-encoder form diagnosis

The eligible RGB pose/feature queue is complete:1,112 videos. Separate Seven, REHAB24 and REHAB26 source models exist; their class coverage union is not a jointly validated full-13 model. Earlier procedural sections below describe the stages at which each utility was added.

`scripts/review_seven_form.py` runs the fixed protocol in `configs/form_probe.json`. It freezes the selected Seven GRU encoder, exercise classifier and exercise embeddings; two equally sized form-only heads compare mean latent pooling against mean/std/max video statistics. It uses complete source-video labels and train-only video-statistics scaling, and opens no final-test features. This is development research on an already selected encoder, not an end-to-end pooling ablation or live/repetition form model.

The actual comparison did not improve form accuracy; the previous source registry remains unchanged. `features/bag_statistics.py`, `training/form_probe.py` and `inference/form_probe.py` implement the representation/head and research-only checksum/domain/parent-encoder compatibility gates. `scripts/verify_form_probe.py <immutable-summary-path>` independently replays both form heads and re-encodes14 real train/validation source videos. Complete logs, predictions, histories and figures are local artifacts. The new code does not modify the pose extractor, parent weights or runtime activation.

## Current implementation

The application supports manual visibility preparation, local static Ghost guides, a stability/countdown transition and a live skeleton. Per-frame analysis now runs inside the capture worker. Sitting mode has an experimental source-calibrated geometry classifier, causal smoothing, duration buckets, sustained warnings and a stop summary. Automatic exercise recognition/form models are pending. All 13 repetition profiles remain disabled until their adapters and thresholds pass validation; no zero count is presented as a working unvalidated counter.

| Location | Responsibility |
|---|---|
| `src/ai_fitness_coach/capture/worker.py` | Background capture and pose inference, bounded latest-frame handoff, cleanup |
| `src/ai_fitness_coach/pose/landmarker.py` | One MediaPipe Tasks Full model, monotonically increasing video timestamps |
| `src/ai_fitness_coach/features/world.py` | Shared causal world-pose normalization, masks, velocities, angles and offline resampling |
| `src/ai_fitness_coach/features/quality.py` | Exercise-chain visibility diagnostics, image bounds and anchor quality |
| `src/ai_fitness_coach/data/groups.py` | Conservative grouping, metadata-coverage proposals and draft approval guard |
| `src/ai_fitness_coach/ui/` | Simple PySide6 interface and the 33-point skeleton renderer |
| `src/ai_fitness_coach/analysis/preparation.py` | Stable visibility, countdown, readiness and immediate pause/reset signals |
| `src/ai_fitness_coach/analysis/repetitions.py` | Complete cycles, partial attempts, side routing and tri-state form bookkeeping |
| `src/ai_fitness_coach/analysis/motion_signals.py` | World-pose angle/relative-height components and bilateral phase projection |
| `configs/counters.json` | All 13 counter profiles; inactive until signal units, adapters and thresholds are validated |
| `configs/exercises.json` | The 13 exercise IDs, variants and design-stage profiles |
| `configs/runtime.json` | Runtime candidates, manual preparation flow and remaining model integrations |
| `configs/posture.json` | Separate posture targets and timing design |
| `scripts/` | App launcher, model setup and local data-audit utilities |
| `tests/` | Rendering, quality-gate and asset-dependent integration checks |

An initial REHAB26-only squat calibration experiment is implemented in `scripts/calibrate_squat_counter.py`; it fits candidates on training subjects and selects on a separate validation subject without opening test arrays. It remains a research candidate with undercounting, not a validated live profile. All 13 live profiles stay disabled. `analysis/side_selection.py` stabilizes tracking evidence; active-leg inference is still pending. A configured target or profile is not proof of an implemented feature.

`scripts/diagnose_squat_counter.py` diagnoses the frozen baseline on training streams only. `scripts/compare_squat_calibration.py` compares four independent train-derived baseline/target pairs using `configs/squat_calibration.json` (research only). It reproduces the original baseline, leaves test arrays unopened and records immutable experiment outputs with hashes. Repeated selection on a single validation subject is development evidence, not an unbiased final score; no live counter is enabled.

## Data and model contracts

`analysis/adaptive_range.py` is a research-only causal range counter. It fits strictly past observations, freezes a range during each attempt and clears calibration on missing measurements. The local comparison in `scripts/compare_adaptive_arm_counters.py` found it worse than the frozen static arm baselines; it is not wired into the UI or worker. `recommend_review_method` prevents equal/worse adaptation from replacing the research baseline. The source loader supports train-only diagnostics and rejects test-coordinate loading.

Arm calibration experiments use `analysis/arm_calibration.py` and `configs/arm_calibration.json` (research only). `scripts/calibrate_arm_counters.py` compares signed body-plane angles with a separate unsigned 3D elevation signal for counting. Elevation cannot identify the exercise plane or correct form. Continuous source-only validation, per-source-angle recall/coverage and immutable provenance are recorded locally; `scripts/verify_arm_calibration.py` checks the contracts. E10/E13 have substantial missed repetitions, so no live profile is enabled.

- Preserve normalized image landmarks separately from estimated world landmarks. The pose representation is `(frames, 33, 4)` with x, y, z and visibility, plus validity/timestamp metadata where required.
- REHAB26 image x/y are pixels; they must not be treated as normalized image coordinates. World coordinates are monocular estimates, not guaranteed physical measurements.
- REHAB24 sensor joints are not directly interchangeable with MediaPipe's 33 joints. A bounded RGB re-extraction pilot is implemented; full extraction is pending.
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

## Feature QA pilot

After the local G4 audit and candidate manifests exist:

```powershell
.\.venv\Scripts\python.exe scripts/pilot_pose_features.py --seconds 4
```

This selects seven audited Seven clips, five clean-view REHAB24 clips and three REHAB26 world arrays, covering all 13 exercise IDs. It writes only ignored derived NPZ files and local reports, with source/model hashes, source label units, timestamps and coordinate-space metadata. It does not capture a camera, download data, assign training labels or create a split. A successful pilot does not certify every source frame or exercise variant.

`configs/features.json` defines the provisional `world_torso_v1` schema: 314 float32 values comprising normalized xyz, visibility, joint masks, causal velocity and masks, eight angles and masks, and a normalization-valid flag. Both hips and at least one reliable shoulder-to-hip segment are required; missing anchors invalidate normalized geometry. Center/scale normalization preserves rotation and anatomical left/right. Zero coordinates are masked placeholders, not predictions.

The capture worker emits native-rate feature frames using the same encoder; the GUI still renders the untouched image landmarks. Offline 20 Hz resampling uses only previous observations and masks stale gaps. Live fixed-rate windows and classifier integration are still pending. Reset feature state between recordings, person tracks or sessions; single-person extraction does not establish identity tracking. Full pose visibility and framing are separate checks.

The pilot's current-extractor and legacy REHAB26 sequences share an explicit representation, but are different source samples. This does not prove equal coordinate distributions or model-version equivalence. Do not infer image dimensions from pixel-coordinate maxima or merge legacy pixel xy into world xyz.

## Visibility and grouping review

With the local audit and initial pilot already present:

```powershell
.\.venv\Scripts\python.exe scripts/extend_pose_quality_pilot.py
.\.venv\Scripts\python.exe scripts/audit_pose_quality.py
.\.venv\Scripts\python.exe scripts/prepare_group_review.py
```

The bounded extension uses 15 existing RGB spans, prioritizing recommended camera views and different source participants for five visibility issues. A recommended view is a metadata candidate, not a guarantee of measurable joints. The diagnostic scans those spans, the initial pilot and all 45 REHAB26 world arrays; visibility is not form accuracy. It leaves low-quality observations unmeasurable. No extra downloads or camera recordings are required.

Exercise profiles distinguish the bilateral framing envelope from complete measurement chains. A one-side chain cannot combine opposite-side fragments; source-defined leg measurement requires explicit side metadata. Manual preparation uses separate `framing_joint_sets`; leg abduction conservatively requires both legs without adding a side selector. Ear landmarks are optional context for shoulder extension. Manual visibility preparation is connected to ready/countdown; repetition and form models remain pending.

## Manual Ghost and preparation

With the audited local sources, group proposals and pose pilots available:

```powershell
.\.venv\Scripts\python.exe scripts/build_ghost_references.py
```

This creates 13 ignored local static skeleton files under `assets/ghosts/`. It uses only source-correct examples in provisional source-local train groups, preserving video-versus-repetition label units. References must be reviewed or regenerated after final split approval. They are visual guides, not certified biomechanical start poses. Legacy pixel coordinates are centered and uniformly scaled only for the reference canvas, never passed into the world feature pipeline. Dataset-derived files and sample-level provenance stay out of the public repository; missing assets produce a text guide.

In manual mode, reliable image joints plus valid world anchors must remain observable for 1.5 seconds before the three-second countdown. No user-to-Ghost pixel matching is performed. After readiness, Ghost hides and the live skeleton continues. Joint loss, stale frames, side changes and large position jumps remove readiness immediately and emit a reset signal for future counters. Recovery requires stability/countdown again; Ghost stays hidden within the active exercise session. Changing exercise/mode or restarting resets preparation. Camera angle and start position are guidance text, not certified geometric decisions. No extra user-facing quality/model switches were added.

`configs/split_policy.json` controls source-local grouping proposals. Participant, recording, synchronized views, filename families, exact duplicates and conservative near-image links remain together. Metadata-only coverage search avoids selecting a participant who performed just one exercise as the entire test group. It never uses model test scores. Near-image components are not verified people or guaranteed duplicates.

All proposal outputs remain ignored under `results/g6_group_review/`; they are not approved training partitions. The REHAB24/26 cross-source identity mapping and posture person/session provenance remain unknown. Matching random seeds across sources does not establish person independence. `require_approved_split` rejects review-only or identity-unverified manifests. Final data-quality approval, full RGB extraction and model training remain pending.

## Resumable full-video pose extraction

```powershell
.\.venv\Scripts\python.exe scripts/extract_pose_cache.py --dry-run
.\.venv\Scripts\python.exe scripts/extract_pose_cache.py --limit 2 --time-budget-s 300
.\.venv\Scripts\python.exe scripts/report_pose_cache.py
```

This developer utility reads only audited local MP4 files: 982 Seven candidates and 130 REHAB24 videos. It never opens a camera or downloads data. It decodes every selected source frame and checks the decoded count, dimensions and FPS against the audit. Missing detections are zero placeholders with an explicit false mask; image-normalized and estimated-world arrays remain separate. Native timestamps are frame-index/container-FPS estimates, not a variable-frame-rate timing certification.

Completed cache files live under ignored `data/interim/rgb_pose_cache/`. Their keys include source SHA, model bundle SHA, MediaPipe/OpenCV versions and extractor implementation hashes. Before reuse, the tool rehashes the source and validates every cached array/CRC and its provenance. Partial, corrupt or incompatible files cannot become completed samples. A temporary NPZ is validated before atomic replacement. No video/window form labels, training splits or fitted statistics are assigned; source metadata remains in separate local run reports.

Resume is at video boundaries. Completed videos are reused; a partially processed video restarts from frame zero to rebuild MediaPipe's tracking history. An OS lock prevents concurrent writers and releases on process exit. The tool reserves disk space, limits the visited video count and enforces a time budget. Exit code 2 means a resumable budget/interruption stop, not successful corpus completion. A decode or provenance error fails the batch and preserves already completed files.

`--limit` includes reused files. To continue traversing the entire queue in bounded sessions, rerun the following command; it skips validated completed videos and proceeds until the time budget expires:

```powershell
.\.venv\Scripts\python.exe scripts/extract_pose_cache.py --limit 1112 --time-budget-s 300
```

For a specific bounded section, use `--offset` with `--limit`. REHAB24 videos with ambiguous repetition boundaries may be decoded for QA, but their uncertain labels remain quarantined. A decoded video does not establish correct person tracking, measurable form, label acceptance or approved person-independent evaluation. REHAB26 world arrays and posture images are separate from this RGB queue. Runtime and size projections from a small batch are approximate preprocessing budgets, not live inference benchmarks.

For an explicitly intended long local run, a larger `--time-budget-s` can be used. A cooperative stop request is a local `results/g6_pose_extraction/STOP` file; the extractor stops between frames without marking the partial video complete. Remove that specific marker when ready to resume. Keep the computer awake for a long run. No power settings are changed by the tool.

## Repetition engine contract

The generic counter requires baseline dwell, a target excursion/dwell and baseline return/dwell, with hysteresis and time bounds. A threshold crossing alone does not count. Missing/low-confidence signals, preparation resets and timestamp gaps abort phase continuity; meaningful incomplete attempts are separate from total repetitions. Default form is unknown, preserving `total = correct + incorrect + unknown`. A late repetition-scoped form result updates the existing event id without adding another repetition. Video-level good/bad labels cannot directly label repetitions.

The exercise registry separates raw threshold units and validated signal adapters from the generic engine. All 13 profiles remain disabled with null exercise thresholds; synthetic test signals are not calibrated exercise angles. Curl counts each complete arm cycle; lunge and leg-abduction routing accepts one active side per cycle. Source-supported right-arm variants are preserved. Bilateral adapters must emit one composite cycle only after both required sides satisfy the phase criteria.

`FramePacket.source_timestamp_s` carries video frame-index/container-FPS or elapsed camera capture time. Invalid video FPS produces no counter timestamp. Preparation, counting and posture time use this clock in the worker; GUI display speed is not movement duration. `AnalysisSession` processes every observation before the latest-frame slot. Context revisions reject stale mode/exercise results; finish interrupts incomplete cycles and preserves summaries. All 13 counters remain unavailable until validated. Synthetic timeline tests establish wiring and accounting, not real-exercise accuracy.

## Experimental sitting posture

`analysis/posture.py` computes aspect-corrected head/torso angles from one complete visible side. Clear face direction, a torso and a usable view are required; missing hips or ambiguous/frontal geometry produce unknown. No synthetic ear correction, hosted API or new camera recording is used. A small local nearest-centroid classifier is calibrated on existing source training images and evaluated on a separate grouped validation proposal. This is a geometry baseline using a pretrained Deep Learning pose estimator, not a newly trained Deep Learning exercise model.

`PostureMonitor` applies causal EMA and sustained-state filtering, then tracks suitable/unsuitable/unmeasurable/paused time. Long unseen intervals are unmeasurable; side/position jumps reset stability. Warning persistence and alert cooldown are separate, so the warning remains visible between alert events. Stop keeps the summary; mode/source changes reset the active analysis. Timing values are in `configs/posture.json`.

After local source download/audit/group review, run:

```powershell
.\.venv\Scripts\python.exe scripts/calibrate_posture_geometry.py
.\.venv\Scripts\python.exe scripts/run_app.py --mode posture
.\.venv\Scripts\python.exe scripts/smoke_integrated_analysis.py
```

The calibration script opens only train/validation source images, uses MediaPipe IMAGE mode, preserves known duplicate/augmentation/near-image groups, and stores a private local artifact in `models/posture_geometry.json`. The unknown person/session provenance still blocks a person-independent result. Unknown predictions stay in the full-denominator evaluation; classified-only accuracy must be accompanied by coverage and all-sample accuracy. Runtime validates calibration/code/pose-bundle compatibility and abstains when the artifact is absent/incompatible. Live VIDEO-mode domain validation and natural sitting-video acceptance remain open. The smoke utility repeats selected existing training still poses at simulated timestamps for UI/timing checks; that is not a posture-video benchmark.

## Offline temporal learning

`training/models.py` implements GRU and 1D-CNN backbones with exactly 13 exercise outputs and an exercise-conditioned binary form head. `features/batch.py` reproduces the live encoder in vectorized offline form; `features/scaling.py` fits masked continuous-channel statistics only on unique training recordings and preserves missing zeros and mask channels. `data/training.py` enforces protocol, class coverage, window bounds, source label units and split guards before feature files are opened.

The implemented preparation CLI currently assembles an explicit REHAB26 E01/E10/E13 source-local pilot. It never opens that source's test coordinates. `full_13` is guarded by approved identity/group splits and still needs the complete RGB/Seven/REHAB24 label-unit assembly; a pilot does not silently approve it. Contained windows use their parent repetition form label as weak supervision; evaluation aggregates predictions to source repetition-views and includes unavailable reference views as unknown. Video form labels may not be silently converted into repetition targets. A later full assembly must handle video bags separately.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_temporal_training.py
python scripts/train_temporal.py
python scripts/verify_temporal_training.py
python scripts/plot_temporal_training.py
.\.venv\Scripts\python.exe scripts/prepare_rgb_features.py
```

Training commands use a separately available PyTorch environment; they do not install Torch into the existing pose/UI environment. The tested training environment is captured in each run config. Learning histories, epoch CSV, confusion matrices, checkpoint hashes and reload validation are private local outputs. `inference/temporal.py` checks schema/catalog/checksum/domain and loads weights with `weights_only=True`; partial coverage is rejected before Torch/weights are needed unless research use is explicitly requested. Even research inference rejects untrained manual exercise labels and an unvalidated pose domain.

`prepare_rgb_features.py` reads only atomic completed pose NPZs, validates their provenance and prepares hash-addressed causal features in a separate directory. It does not open the camera, infer new poses, assign training labels, fit a scaler or approve a split. Its own writer lock does not interfere with RGB pose extraction. Re-running reuses compatible features and catches up newly completed videos; deterministic future-holdout preprocessing is distinct from model fitting/evaluation. It never reads REHAB26 test arrays.

## Contribution and publication rules

Keep the UI simple. Do not reintroduce user-facing model-quality, resolution, smoothing or detailed face/hand switches. Preserve the original Pose33 face/hand rendering and current foot display; do not add an unvalidated ear offset.

Show honest implementation status and real measurements. Do not publish invented accuracy/FPS, sample-level reports, participant records, screenshots containing people, signed export links or credentials. Review the staged file list before every public commit. A private output does not become publishable merely because a script produced it.

No project code license has been selected yet. Dataset and third-party model terms remain separate from the source code.

## Motion components before calibration

`analysis/motion_signals.py` extracts components for all 13 configured exercises from explicitly declared world landmarks. Optional normalized image landmarks add bounds/visibility checks. Missing joints, degenerate geometry, unsupported sides and unknown active legs produce unmeasurable results. It does not classify exercises or form. Angles use degrees; wrist height and foot offsets use torso-relative lengths. Raw component units are separate from learned-model feature units.

Body-relative planes distinguish lateral abduction from backward shoulder extension. Camera depth is still a monocular estimate, not a physical measurement. Mathematical rotation/scale invariance of this code does not establish viewpoint robustness of the underlying pose model. Bilateral phase projection requires separate elbow/height calibrations for both sides; an average or one arm reaching target cannot complete the movement.

```powershell
.\.venv\Scripts\python.exe scripts/audit_motion_signals.py
```

This QA uses local provisional-train reference neighborhoods. It writes ignored snippets/reports and compares selected views without fitting thresholds or enabling counters. Source metadata provides active-leg context only in unambiguous interval interiors; this is not online active-side inference. Registry profiles stay disabled until calibration is validated.

For long preprocessing independent of chat process sessions, run `scripts/continue_pose_extraction.py` from your own project terminal. It waits for an existing cache writer before starting the usual extraction CLI, respects STOP, and never kills another worker. Keep the terminal/computer running. A launcher may be present in the private local workspace; it is not a required public repository file. Always inspect actual cache progress/lock rather than assuming an old running-status report is current.


## Source-unit training

See the local source-unit training notes for prepare_bag_training.py, train_temporal_bags.py, verify_temporal_bags.py and plot_temporal_bags.py. Video/repetition-view targets stay on bags, never on windows. report_training_readiness.py joins all13 source metadata with available features without opening held-out coordinates. Seven preparation waits for all seven source movements and all required train/validation feature files. Bag checkpoints use a separate research-only loader/schema; they cannot replace live-window models.


## Source recognition expansion

The local source-expansion notes documents rehab24_recognition_pilot, immutable input/index snapshots, per-protocol run pointers, --summary replay/plots and analyze_source_errors.py. REHAB24 video targets are exercise-only; all form targets remain -1 and untrained form outputs/metrics are absent. finish_seven_training.py uses an existing training Python and waits for the existing pose worker, then runs the source-seven preparation/training/verification chain with bounded waiting and per-stage logs. It never starts a second pose extractor.
