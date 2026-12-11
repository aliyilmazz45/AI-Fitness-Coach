# AI Fitness Coach

A local Python desktop project for a Deep Learning course, covering **13 exercises and a separate sitting-posture module**. It combines MediaPipe Pose33, PyTorch temporal models, OpenCV and PySide6.

**Status: in development.** Registered dataset videos can produce source-unit recognition and manual form predictions in the UI after playback finishes. Reliable live exercise recognition, form assessment and all 13 repetition profiles are **not accepted for use yet**. See the [current public status](docs/PUBLIC_STATUS.md).

## What currently works

- Camera/existing-video capture, background pose processing and a live 33-point skeleton.
- All 13 manual exercise choices, framing checks, stable preparation and countdown.
- Local source-derived Ghost guides during preparation; the Ghost hides after readiness while the live skeleton remains visible. Ghost assets require local source preparation.
- Registered-source video recognition and exercise-conditioned form inference in a separate background process, with video/annotation boundaries preserved.
- Per-channel form feedback delivery, explicit uncertainty, stale-result cancellation and supported-joint highlighting. No accepted live form provider is enabled.
- Full-cycle counter engines and an offline evaluation pipeline for every exercise; live profiles remain disabled because acceptance is incomplete.
- Experimental sitting-posture geometry and appropriate/inappropriate/unmeasurable duration tracking when a compatible local artifact is present.
- Reproducible source audits, grouped-training utilities, checkpoint verification, tests and performance reporting.

## Measured results and limits

| Measurement | Result | Scope |
| --- | ---: | --- |
| Exercise recognition accuracy | 95.35% | Conditional source-unit validation across 13 classes |
| Separate form accuracy | 58.18% | Conditional manual source-unit validation; insufficient for reliable live assessment |
| Processing throughput | 27.13 FPS | One 129-frame prerecorded-video run; not a general live-camera benchmark |
| Runtime test run | 215 passed, 12 skipped | Existing local environment; missing training dependencies account for skips |
| Model tests | 25 passed | Separate PyTorch environment |

These are different evaluation units. Dataset views are correlated, cross-source identity independence remains unresolved, and the final test has not been evaluated. Source-video labels are not frame or repetition labels. Detailed counter errors and live product acceptance remain open; passing software tests does not establish exercise accuracy.

## Exercise scope

| Category | Exercises |
| --- | --- |
| Bodyweight | Bodyweight Squat; Push-up |
| Dumbbell | Alternating Dumbbell Biceps Curl; Dumbbell Shoulder Press; Bent-over Dumbbell Row; Overhead Triceps Extension; Dumbbell Side Bend |
| Functional | Incline Push-up; Stationary Lunge; Standing Arm Abduction; Standing Leg Abduction; Arm V-W; Standing Shoulder Extension |

Sitting posture is independent of these 13 exercises. It tracks time, not repetitions, and is not a medical diagnostic system.

## Quick start — Windows

```powershell
git clone https://github.com/aliyilmazz45/AI-Fitness-Coach.git
cd AI-Fitness-Coach
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-runtime-lock.txt
.venv\Scripts\python.exe scripts/download_pose_model.py
.venv\Scripts\python.exe scripts/run_app.py
```

After setup, double-click **Baslat.cmd**. The interface is Turkish. The tested runtime and training environments are separate; a fresh-machine installation has not yet been accepted. Source datasets, trained weights, Ghost references, private split manifests and research outputs are intentionally excluded from Git. A fresh clone supports pose/UI setup, but trained-source inference and source-derived guides require those separately prepared local artifacts. No prebuilt executable is provided.

Choose **Kamerayı başlat**, **Hazır video aç**, or **Durdur**. Camera frames are processed locally and are not recorded or collected for training. If the camera cannot open, check device access and the selected camera number; camera access failed in the most recent automated environment.

For registered source videos, choose the matching exercise manually before opening a file. Full-source results appear only after natural video completion. Automatic mode does not assume its predicted class is correct for form assessment; manual form output is withheld. Source summaries never update live repetition counters.

See the [Turkish user guide](docs/USER_GUIDE.md), [development guide](docs/DEVELOPMENT.md) and [dataset notes](docs/DATA_SOURCES.md).

## Tests and research tools

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
python -m unittest discover -s tests -p 'test_*models.py' -v
```

The second command requires a compatible PyTorch environment. Some tests and research scripts require ignored local source manifests, verified features or checkpoints; the complete recorded suite is not a clean-clone acceptance guarantee. Product scenarios in `tests/test_cases.csv` remain NOT_RUN.

Research entry points include `scripts/train_current13.py`, `scripts/train_form_duration.py`, `scripts/evaluate_all_counters.py`, `scripts/analyze_source_video.py` and `scripts/report_project_status.py`. Their input configurations reference local experiment artifacts. Do not treat these as a bundled dataset or rerun completed training merely to launch the UI.

## Data and licensing

Sources: Seven Fitness Exercises V3, REHAB24-6, REHAB26-ViewAngles and the sitting-posture source described in [DATA_SOURCES](docs/DATA_SOURCES.md). Dataset and model licenses remain separate from this repository; some source use is restricted to non-commercial research. Only free existing sources are used; no private training videos are collected.

No project source-code license has been selected. The three-page course PDF and PPTX presentation are not included in this update.
