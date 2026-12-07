# AI Fitness Coach

**Real-Time Exercise Recognition, Form Assessment, Repetition Counting and Posture Analysis Using Deep Learning**

A Deep Learning course project targeting **13 mandatory exercises and an independent sitting-posture module**, built as a local Python desktop application.

> **In development.** The current prototype displays camera or video frames with a real MediaPipe skeleton in a responsive PySide6 interface. Exercise recognition, form assessment, repetition counting, Ghost Overlay and sitting-posture assessment are planned and are not implemented yet. No trained exercise classifier or final accuracy results are included.

## Current progress

| Area | Status |
|---|---|
| Local camera/video capture and 33-point skeleton | Implemented |
| Background pose worker and start/stop/restart controls | Implemented |
| Menu with all 13 exercise choices | Implemented; analysis not connected |
| Source-data audit and duplicate/label quality gates | Initial automated audit completed; quality issues remain open |
| Shared feature pipeline and subject/group splits | Next development stages |
| Exercise/form models, counters, Ghost and posture module | Planned |

The data audit found contradictory duplicate videos, uncertain repetition boundaries and possible image leakage across supplied splits. These require quality gates before training; downloaded data is not automatically training-ready. No benchmark or model accuracy is claimed.

## Exercise scope

| Category | Mandatory exercises |
|---|---|
| Bodyweight | Bodyweight Squat; Push-up |
| Dumbbell | Alternating Dumbbell Biceps Curl; Dumbbell Shoulder Press; Bent-over Dumbbell Row; Overhead Triceps Extension; Dumbbell Side Bend |
| Functional | Incline Push-up; Stationary Lunge; Standing Arm Abduction; Standing Leg Abduction; Arm V-W; Standing Shoulder Extension |

Sitting posture is a separate module with suitable, forward-lean and backward-lean targets, subject to supported data. No-person and unmeasurable are runtime states. It tracks time rather than repetitions and is not a medical diagnostic system.

## Intended application flow

1. Select an exercise or use automatic recognition once its model is available.
2. A Ghost reference explains camera angle, starting position and required body regions. Pixel-perfect silhouette matching is not required.
3. Once the required joints are reliably framed and the ready/countdown stage completes, the Ghost disappears.
4. The user's **live skeleton remains visible throughout the exercise**. Supported form errors will be highlighted and explained with text.
5. Completed repetitions are tracked independently of form quality; correct, incorrect and unmeasurable repetitions remain distinguishable. A session summary is planned.

Missing joints must produce an unmeasurable/framing warning, not a fabricated form error. Detailed error explanations require suitable annotations or validated geometric rules.

## Quick start — Windows / Python 3.12

```powershell
git clone https://github.com/aliyilmazz45/AI-Fitness-Coach.git
cd AI-Fitness-Coach
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime-lock.txt
.\.venv\Scripts\python.exe scripts/download_pose_model.py
.\.venv\Scripts\python.exe scripts/run_app.py
```

The pose downloader retrieves the official MediaPipe Full bundle, approximately **9.4 MB**, and records its source and local checksum. Existing weights are checked before reuse. Model weights are not bundled with Git.

After setup, double-click **Baslat.cmd** or use the final command above. Click **Kamerayı başlat** to start the selected camera, **Hazır video aç** to open an existing local clip, and **Durdur** to stop. Close other programs using the camera if the device cannot open. The interface is currently in Turkish.

The camera pipeline runs locally and does not save camera footage or create a private training dataset. Landmark positions are estimates; occlusion, angle, lighting and partial framing can reduce reliability. The current exercise selector does not yet generate exercise or form predictions.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Rendering and data-quality unit checks run without datasets. Real pose/video integration tests require the separately downloaded Full model and a local Seven Fitness test clip; they are skipped when those assets are absent. The planned exercise acceptance scenarios in `tests/test_cases.csv` remain **NOT_RUN**.

`requirements-runtime-lock.txt` records the tested Windows/Python runtime. `requirements.txt` additionally lists training/offline candidates; training dependencies and GPU support have not been validated as a complete environment.

## Architecture and development

Camera/video frames pass through a background capture/MediaPipe worker to a single latest-frame slot consumed by the GUI. Image landmarks and world landmarks remain separate. The initial prototype uses one Full pose model and a simple interface.

Planned learning experiments compare a small number of temporal models, initially GRU and 1D-CNN. Model selection uses validation data; final testing must respect participant, recording, camera-view and duplicate groups.

- [Development guide](docs/DEVELOPMENT.md): modules, data contracts, tests and current limitations.
- [Data sources](docs/DATA_SOURCES.md): approved sources, label units and local data setup.

## Repository contents and data handling

This public repository contains source code, tests, safe configuration templates and curated documentation. The `.gitignore` uses an explicit root allowlist and excludes:

- Raw/processed datasets, downloaded annotations, sample manifests and local split files.
- Model weights, checkpoints, local environments and caches.
- Images, videos, screenshots, recordings, logs and generated audit outputs.
- Conversation exports, reference documents, workspace memory and machine-specific notes.
- Credentials, environment files and local download/export state.

Datasets are obtained separately from their official sources under their own terms; this repository does not redistribute them. No private camera training collection is part of the project.

Academic targets are a working UI, evaluated Deep Learning methodology, a three-page report and a PPTX presentation. The implementation and results will be updated as those stages are completed.
