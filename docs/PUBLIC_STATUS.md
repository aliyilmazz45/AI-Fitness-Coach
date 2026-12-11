# Public project status — 11 December 2026

This page summarizes local evidence without publishing participants, sample-level outputs, weights or private workspace notes.

| Area | Current state |
| --- | --- |
| Pose/UI and manual preparation | Implemented; Full Pose33, stable framing, countdown and Ghost-to-live-skeleton transition |
| Registered source-video recognition/form | Implemented with hash, role, annotation-unit and natural-EOF guards |
| Trained 13-class recognition candidate | Conditional validation accuracy95.35%; not accepted as a live frame recognizer |
| Separate form candidate | Conditional validation accuracy58.18%; insufficient and not activated live |
| All13 count candidates | Evaluated on continuous source recordings; live profiles remain disabled |
| Posture | Experimental source-image geometry and duration tracking; physical-camera acceptance pending |
| Runtime verification | 227 tests:215PASS/12SKIP;25 separate model tests;27 project contract checks |
| Source-inference integration | Four-source-record replay232annotation units plus all13 exercise pipeline checks |
| Performance | 129 processed RGB frames,27.13processingFPS,47.11ms posep95,51.18ms workerpipelinep95 in one recorded-file run |
| Physical camera | Latest camera0 attempt could not open; no physical exercise/posture acceptance claimed |
| Product acceptance | 154 scenarios remain NOT_RUN; software fixtures are not substituted for physical acceptance |
| Course PDF/PPTX | Not prepared in this update |

The counter review fits fixed TRAIN-only quantile ranges and preserves source-side uncertainty. Seven Fitness has video-level form labels without verified repetition-count ground truth. REHAB24 count comparisons remain conditional on source annotation semantics. REHAB26 counts refer to published repetition views. Some count errors remain high; thresholds were not loosened to claim a pass.

Global participant independence across sources is unresolved. No final-test accuracy, live form accuracy or universal FPS is claimed. Unknown/unmeasurable states remain distinct from incorrect form. All13 exercises and the separate posture module remain required.

The public repository includes code, configurations, tests and curated documentation. Local research indexes, model weights, datasets, images, result logs and chat handoff notes are intentionally not published. See [README](../README.md) for setup requirements and [USER_GUIDE](USER_GUIDE.md) for current behavior.
