# AI Fitness Coach

A local computer-vision desktop prototype built for a Deep Learning course. It explores exercise recognition, repetition counting and form assessment across **13 exercises**, with a separate sitting-posture module.

**Development discontinued on 11 December 2026.** This repository is retained as a portfolio and research record. The implementation, experiments and limitations are preserved; this is an unfinished prototype, not a validated fitness-coaching product. No further development is currently planned.

## What was built

- A Turkish PySide6 desktop interface with camera/video input and background processing.
- MediaPipe Full Pose33 estimation, live skeleton rendering, framing checks and a preparation countdown.
- Manual exercise selection and sliding-window automatic recognition with temporal smoothing.
- A causal, person-adaptive repetition counter with hysteresis and bilateral/alternating-side handling.
- Exercise-specific correct/incorrect/uncertain form models; set and repetition labels are kept distinct.
- A temporal 1D-CNN ensemble used for E10 form assessment, exported to a NumPy-only runtime.
- Source-derived Ghost guides during preparation, when local references are available.
- Experimental sitting-posture classification and appropriate/inappropriate/unmeasurable duration tracking.
- Data audits, grouped evaluation, missing-data handling, model export, software tests and performance measurements.

## Architecture

RGB input passes through MediaPipe pose estimation. Geometric signals feed the adaptive counter, exercise-specific form models and the automatic recognizer. A worker thread updates session state while the UI displays the skeleton, feedback and counters.

The current recognizer is multinomial logistic regression over 3-second signal windows. Form assessment uses logistic regression or gradient boosting, plus a three-member dilated 1D-CNN ensemble for E10. MediaPipe is pretrained; the exercise/form models were trained locally. PyTorch is used for research/training, while the exported live models run with NumPy.

**Stack:** Python, MediaPipe, OpenCV, NumPy, PySide6, PyTorch and scikit-learn.

## Final measured snapshot

| Measurement | Result | Evaluation scope |
| --- | ---: | --- |
| Exercise recognition | **84.95% accuracy / 0.8363 macro F1** | 3,422 validation windows; fresh frozen-model inference |
| Recording-level recognition | **94.70% accuracy** | Mean window probabilities over 151 validation recordings |
| Form classification | **69.37% accuracy / 0.6937 macro F1** | Recomputed stored person-group out-of-fold predictions, 6,778 units |
| Form, equal weight per exercise | **65.11% accuracy** | Mean of the 13 per-exercise accuracies |
| Exact repetition counts | **13/39 recordings (33.33%)** | Fresh replay against published counts; seven exercises have reference data in this audit |
| Manual / automatic / posture processing | **34.1 / 28.4 / 39.0 FPS** | Short 640x480 video, actual CPU worker, excluding UI rendering |
| Runtime software tests | **229 passed, 12 skipped** | 241 tests in the existing local environment |
| Project contract checks | **27 passed** | Configuration and repository checks |

These measurements have different units and must not be combined into one project accuracy. The deployed form models were refit on TRAIN+validation; running those weights on validation is not a new held-out evaluation. The final test remains unevaluated. See [final status and per-exercise results](docs/PUBLIC_STATUS.md).

## Why development stopped

The prototype established the end-to-end pipeline, but form quality and counting robustness did not reach the intended standard. Results vary substantially by exercise and view; some movements lack repetition-reference labels. Synthetic stress tests also exposed false counts under joint jitter and loss of missingness during CNN interpolation. Full physical-camera acceptance was not completed. The project was stopped rather than presented as finished.

## Exercise scope

| Category | Exercises |
| --- | --- |
| Bodyweight | Bodyweight Squat; Push-up |
| Dumbbell | Alternating Dumbbell Biceps Curl; Dumbbell Shoulder Press; Bent-over Dumbbell Row; Overhead Triceps Extension; Dumbbell Side Bend |
| Functional | Incline Push-up; Stationary Lunge; Standing Arm Abduction; Standing Leg Abduction; Arm V-W; Standing Shoulder Extension |

Sitting posture tracks duration, not repetitions. It is an experimental non-medical feature. No exercises were removed before development stopped.

## Run locally - Windows

```powershell
git clone https://github.com/aliyilmazz45/AI-Fitness-Coach.git
cd AI-Fitness-Coach
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-runtime-lock.txt
.venv\Scripts\python.exe scripts/download_pose_model.py
.venv\Scripts\python.exe scripts/run_app.py
```

After setup, `Baslat.cmd` launches the app. Camera/video processing stays local; the app does not record camera input for training. A fresh-machine installation has not been accepted, and no packaged executable is supplied.

The repository includes three small exported JSON models. The pretrained MediaPipe binary must be downloaded separately. Datasets, pose caches, private manifests, historical PyTorch checkpoints, Ghost reference JSONs and sample-level results are excluded. Source-derived Ghosts and historical registered-source analysis require separately prepared local artifacts; see [models](models/README.md), [data](data/README.md) and [Ghost guides](assets/ghosts/README.md).

## Tests and research

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -t tests
.venv\Scripts\python.exe scripts/check_project.py
```

Some tests need local artifacts or optional training dependencies; the recorded local suite is not a clean-clone acceptance guarantee. Independent audit scripts and reproduction boundaries are documented in the [development guide](docs/DEVELOPMENT.md). Completed training need not be rerun to launch the UI.

## Documentation and data

- [Final status, per-exercise metrics and unresolved issues](docs/PUBLIC_STATUS.md)
- [Usage and behavior](docs/USER_GUIDE.md)
- [Development and evaluation](docs/DEVELOPMENT.md)
- [Dataset sources, attribution and restrictions](docs/DATA_SOURCES.md)

Existing sources include Seven Fitness V3, REHAB24-6 and REHAB26-ViewAngles; UL-RED was used for separate external counting checks. Data/model terms are separate from repository code, including academic/non-commercial restrictions where applicable. No project source-code license has been selected. Dataset provenance and license notes do not grant unrestricted redistribution or commercial use of trained artifacts.

The planned course PDF/PPTX and full product acceptance were not completed. The repository remains available to document the implementation and research work.


## Final preservation - 13 December 2026

Local development files are being removed at the author's request. Published source/models and sanitized development results remain available. See [archive and recovery](docs/ARCHIVE_AND_RECOVERY.md), [aggregate measurements](docs/ARCHIVE_RESULTS.json), and the separate [recognition/count-only experiment branch](https://github.com/aliyilmazz45/AI-Fitness-Coach/tree/archive/recognition-counter-20261213). The main implementation remains the D81 shutdown snapshot.
