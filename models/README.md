# Model artifacts

Development stopped on 11 December 2026. The final live prototype uses the following small exported JSON artifacts, included in Git:

| File | Purpose |
| --- | --- |
| `live_recognition_d79/model.json` | TRAIN-only 13-class window recognizer; multinomial logistic regression |
| `rep_form_d79/form_models.json` | Exercise-specific feature models: logistic regression / gradient boosting |
| `rep_form_d79/form_sequence.json` | Three-member temporal 1D-CNN ensemble; enabled for E10 |

The directory names retain D79 for compatibility; the form exports include later D80 changes. JSON files contain trained model parameters, including CNN weights. Their format does not make them untrained configuration files.

## Pretrained pose dependency

Download MediaPipe Full separately:

```powershell
.venv\Scripts\python.exe scripts/download_pose_model.py
```

This supplies `pose_landmarker_full.task`. Pose estimation is pretrained; it does not itself classify the 13 exercises or judge exercise form. MediaPipe binaries and historical PyTorch checkpoints are excluded from Git.

## Evaluation boundaries

The recognizer was trained on TRAIN only. Final exported form models were refit using TRAIN+validation; independent form results come from saved evaluation predictions, not a fresh validation replay with those exported weights. Seven Fitness form models use set/video labels; REHAB models use repetition units. E12 form has a 30-90 degree view requirement.

Runtime inference needs NumPy rather than PyTorch/scikit-learn. Research training uses a separate compatible environment. Model/data use remains subject to upstream terms; see [data sources](../docs/DATA_SOURCES.md) and [final status](../docs/PUBLIC_STATUS.md).
