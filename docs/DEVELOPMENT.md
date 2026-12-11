# Development and evaluation

Development was discontinued on 11 December 2026. This guide describes the final D81 prototype; earlier research utilities remain in the repository for reference. They are not all part of the active runtime.

## Runtime structure

- `src/ai_fitness_coach/capture/worker.py`: camera/video capture, pose estimation and worker-owned analysis.
- `src/ai_fitness_coach/pose/landmarker.py`: MediaPipe image/world coordinate extraction.
- `src/ai_fitness_coach/analysis/session.py`: manual, automatic and posture session state.
- `analysis/rep_signals.py` and `analysis/adaptive_counter.py` under the same package: geometric signals and causal cycle counting.
- `analysis/live_coach.py`: count events, form models, uncertainty and E12 view gating.
- `analysis/live_recognition.py`: 3-second windows, 0.5-second update interval, smoothing and stability.
- `analysis/rep_form.py` and `analysis/form_sequence.py`: NumPy inference for exported models.
- `configs/`: exercise catalog, counter settings, posture and view requirements.

The original fixed-profile counter and source-unit Torch inference paths remain for historical compatibility. They must not be mistaken for the current live coach. Posture is a separate duration-tracking path.

## Environments and artifacts

Use the runtime requirements and setup in [README](../README.md). Research scripts need compatible PyTorch/scikit-learn environments and separately prepared local source artifacts. The public checkout does not bundle datasets, caches, manifests or all historical checkpoints. Do not rerun training just to launch the app.

## Final independent audit

```powershell
.venv\Scripts\python.exe scripts/audit_runtime_d81.py
.venv\Scripts\python.exe scripts/audit_worker_d81.py
.venv\Scripts\python.exe scripts/audit_sampling_d81.py
```

These scripts require the existing local `data/interim/rep_dataset` cache and saved experiment predictions. They do not work from a clean clone alone. They perform no training, camera access or closed-test evaluation. Outputs go under ignored `results/independent_audit_d81/`.

- Runtime audit replays the frozen recognizer on validation, reconstructs stored form OOF metrics, reruns all 39 labeled validation counts, and measures cached-skeleton and RGB processing.
- Worker audit creates a bounded video derivative from an existing validation source, measures actual manual/automatic/posture workers, and runs synthetic jitter/interpolation probes.
- Sampling audit compares the same deterministic validation windows at frame strides 1/2/3. Those strides are not uniform FPS labels across mixed sources.

The form reconstruction checks bag-ID alignment. Source recordings are not relabeled, and deployed TRAIN+validation form weights are not used to invent independent validation accuracy.

Other research entry points include `train_live_recognition.py`, `train_rep_form_d80.py`, `train_form_sequence.py`, `evaluate_counter_d80.py` and `evaluate_counter_ulred.py`. Their inputs and outputs depend on the historical local research workspace. Counter evaluation is not counter neural-network training.

## Checks

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -t tests
.venv\Scripts\python.exe scripts/check_project.py
```

The final local run had 229 passing tests, 12 skips and 27 passing project checks. Software tests do not validate real-world coaching accuracy. Physical acceptance scenarios remain incomplete.

Before publishing an explicitly staged change, `scripts/check_publication.py` checks the staged path allowlist and common credential patterns. Raw/derived data, participant-level outputs, local memory and binary model artifacts stay ignored. Three small JSON model exports are explicitly allowlisted.

## Preserved limitations and possible future work

Form quality is uneven; some exercises have no repetition reference. Cross-source participant overlap is unresolved. Low-visibility finite coordinates can reach the adaptive counter. Synthetic E07 jitter caused false counts. CNN resampling can obscure internal missingness. View-config load failure currently removes angle restrictions. Recognition response also includes window/stability delay.

If development is resumed, address measurement validity and these failure cases before larger model substitutions. Compare changes on the same grouped data with coverage and latency, then complete camera acceptance. RepNet was discussed but never integrated. The final test should remain reserved until model choices are frozen. See [final measured status](PUBLIC_STATUS.md).
