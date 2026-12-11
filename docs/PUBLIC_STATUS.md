# Final project status - 11 December 2026

**Development discontinued by the author.** The repository is preserved as an unfinished research/portfolio prototype. All 13 exercises and the separate posture module remain in code; scope-reduction scenarios were considered but not applied. No further work is currently planned, and the final test, physical acceptance, PDF and PPTX were not completed.

## Implemented snapshot

The current live path includes MediaPipe Full Pose33, a Turkish desktop UI, manual preparation, an adaptive counter, per-exercise form models and sliding-window automatic recognition. Posture tracks duration independently. Small JSON live models are included; source-derived guides and historical Torch workflows require local artifacts.

## Per-exercise measurements

Recognition is fixed-validation window recall, freshly inferred from the deployed TRAIN-only recognizer. Form is accuracy from stored person-group out-of-fold predictions, independently recomputed. These columns have different units and sample counts. E02-E07 form labels are set/video level; other form units are repetition based.

| ID | Exercise | Recognition | Form OOF | Count MAE | Exact count recordings |
| --- | --- | ---: | ---: | ---: | ---: |
| E01 | Bodyweight Squat | 86.86% | 69.30% | 1.00 | 57.14% (7 records) |
| E02 | Push-up | 92.22% | 70.00% | Not measured | - |
| E03 | Alternating Dumbbell Biceps Curl | 82.80% | 64.75% | Not measured | - |
| E04 | Dumbbell Shoulder Press | 92.81% | 64.46% | Not measured | - |
| E05 | Bent-over Dumbbell Row | 84.00% | 59.17% | Not measured | - |
| E06 | Overhead Triceps Extension | 88.10% | 53.54% | Not measured | - |
| E07 | Dumbbell Side Bend | 86.73% | 66.67% | Not measured | - |
| E08 | Incline Push-up | 83.33% | 67.01% | 2.50 | 0.00% (4 records) |
| E09 | Stationary Lunge | 56.88% | 55.19% | 0.75 | 50.00% (4 records) |
| E10 | Standing Arm Abduction | 75.28% | 73.56% | 1.33 | 44.44% (9 records) |
| E11 | Standing Leg Abduction | 91.94% | 67.46% | 1.83 | 33.33% (6 records) |
| E12 | Arm V-W | 84.23% | 61.08% | 2.50 | 16.67% (6 records) |
| E13 | Standing Shoulder Extension | 97.48% | 74.23% | 10.00 | 0.00% (3 records) |

The count audit covers 39 validation recordings and 1,459 reference repetitions. Fresh replay reproduced the prior D80 predictions exactly; 13/39 recordings had an exact count. Pooled recording MAE was2.26 repetitions. E13 recordings contain roughly111 repetitions each, so its MAE10 corresponds to about9% relative error. MAE values across differently sized sets are not directly comparable.

Overall recognition:84.95% window accuracy,0.8363 macro F1;94.70% recording accuracy over151 recordings. Form:69.37% pooled OOF accuracy,0.6937 binary macro F1;65.11% when exercise accuracies receive equal weight.

The historical fixed-validation form result was69.70% (1095/1571). D81 angle filtering gave70.09% on covered units at97.26% coverage; this is not70.09% over all samples. Deployed form weights were refit on TRAIN+validation. The final choices were informed by validation, so these figures are development estimates, not an untouched final test. Global REHAB24/26 person independence remains unresolved.

## Performance and software verification

| Actual CPU worker mode | FPS | Pipeline p95 |
| --- | ---: | ---: |
| Manual | 34.07 | 45.06ms |
| Automatic | 28.37 | 54.30ms |
| Posture | 38.97 | 35.30ms |

Each mode processed the same180-frame640x480 validation-video derivative. Model setup, UI rendering and camera-driver delay are excluded. The manual run includes preparation rather than sustained exercise acceptance. Separate RGB pose/coach/recognizer runs measured approximately30-33FPS. Neither short benchmark establishes universal or sustained FPS. Recognition adds its3-second context window and stability delay.

The final local suite ran241 tests:229 passed and12 skipped, with27 passing project contract checks. Clean-clone installation and full physical-camera acceptance remain unverified. Posture FPS is not a measured posture-classification accuracy.

## Known limitations preserved at shutdown

- Form remains weak for several exercises, especially E06, E09 and E05. No high-accuracy coaching claim is supported.
- E02/E04/E05/E06 have no repetition-reference validation. E03/E07 have separate limited external depth-skeleton evidence; that does not establish RGB-camera count accuracy.
- The direct counter accepted low-visibility finite coordinates. A synthetic stationary pose with10mm per-joint Gaussian jitter produced14 false E07 counts in60seconds. This bypassed preparation and is not a natural-rest false-positive rate.
- A CNN interpolation stress probe retained only0.67% finite input values yet produced100% finite interpolated values, hiding internal missingness.
- E12 form uses a30-90 degree view requirement. Missing/corrupt view configuration currently removes restrictions rather than failing closed.
- Recognition of rest/unknown, transitions, occlusion and all13 physical exercise scenarios lacks full independent acceptance.
- Seven set labels cannot establish correct/incorrect form for every individual repetition. Feature explanations are not validated anatomical error diagnoses.
- Dataset views are correlated; cross-source identity overlap and domain shifts limit generalization claims.

RepNet, further model replacements and the proposed robustness fixes were not implemented. Development stopped without hiding these limitations or reducing the exercise scope.

## Reproduction and distribution

See [development](DEVELOPMENT.md) for audit scripts and local-artifact requirements. No training, final-test evaluation or camera capture was performed by the final independent audit. Public figures summarize evidence without distributing participant-level outputs or raw data.

Code, configuration, tests, three exported JSON models and curated documentation are public. Datasets, video derivatives, private manifests, handoff notes, Ghost JSONs and historical binary checkpoints remain local. Upstream data/model terms apply; see [data sources](DATA_SOURCES.md).
