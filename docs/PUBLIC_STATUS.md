# AI Fitness Coach - archived recognition/count-only experiment

Historical D82/D83 research variant, preserved on 13 December 2026 before local cleanup. Development has stopped. This branch is not the chosen main implementation and is not a completed high-accuracy fitness product.

## Scope
13-class automatic exercise recognition and repetition counting, with manual fallback. Exercise form classification and error explanations are disabled; posture is not exposed in the active UI. This branch preserves the later source, tests and configuration. The trained six-second MLP JSON recognizer is intentionally excluded from this public archive; automated publication review rejected that new derived model artifact because participant-data publication authorization was not established. No replacement D81 weights are bundled under the same filename. The counter uses geometric signals/state logic; it is not a neural repetition model.

## Recorded development results
Recognition: 88.79% window accuracy over 2,052 validation windows; 98.01% recording accuracy over 151 recordings. Source-prefixed grouping does not establish independence across overlapping dataset identities.
Automatic counting: 4/39 recordings exact; D83 baseline event F1 0.8845 and MAE 4.3846. D83 proposed automatic changes were rejected; only an E08 manual adjustment was accepted. These figures concern this experimental pipeline, not the different D81 manual counter.
The D82 short RGB GUI demonstration processed 750 frames at 20.74 processing FPS and displayed five squat reps; this is not a universal real-world performance guarantee.
The historical D82 software run reported 236 passes, 12 skips and 29 contract checks. These were not rerun during archival. Physical acceptance and an untouched final test were not completed.

## Install and run
Use the original [runtime setup instructions](docs/USER_GUIDE.md) and requirements-runtime-lock.txt with a compatible Python environment. Download the MediaPipe pose dependency using scripts/download_pose_model.py. This historical branch is not a complete runnable recognition bundle: automatic recognition requires separately regenerated compatible six-second model parameters; the original local experimental weights are not preserved here. Use main for the selected public prototype.
Docs describing form/posture as active are historical D81 documentation and are superseded on this branch by configs/product.json and this README.
Training command wrappers require the licensed local datasets/caches described in docs/DATA_SOURCES.md; those were excluded and are not recreated by cloning. Local HTML result openers reference ignored run reports and need regeneration.

## Evidence and main snapshot
See [archive/recovery](docs/ARCHIVE_AND_RECOVERY.md) and [aggregate results](docs/ARCHIVE_RESULTS.json).
The selected shutdown prototype is preserved on [main](https://github.com/aliyilmazz45/AI-Fitness-Coach/tree/main).
