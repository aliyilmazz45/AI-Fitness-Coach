# Preservation and local cleanup - 13 December 2026

Development remains discontinued. The main branch preserves the previously selected D81 shutdown implementation; recognition/count-only D82/D83 work is archived separately on [archive/recognition-counter-20261213](https://github.com/aliyilmazz45/AI-Fitness-Coach/tree/archive/recognition-counter-20261213).

## What is preserved
The main source, configurations, tests and three exported runtime JSON models were already published. This final preservation adds a sanitized aggregate [results file](ARCHIVE_RESULTS.json) and the later experimental source branch. No participants, recording IDs, local absolute paths, source videos, raw datasets, private handoff notes or credentials are included in the new aggregate file. The new D82 trained recognizer is excluded: automated review rejected publication of that derived artifact because participant-data publication authorization was not established. The experimental branch contains source and aggregate measurements, not its trained six-second weights.

D81 results retain their original measurement units. D82 uses a different six-second recognition window and an automatic counter pipeline. These are distinct development protocols; their scores must not be combined or advertised as an independent final-test gain. The D82 recognition run had 88.79% window accuracy and 98.01% recording accuracy; automatic counting was exact on only 4 of 39 validation recordings. Later D83 automatic tuning was rejected; E08 received a manual-mode adjustment. See the JSON for aggregate evidence and the existing public status for limitations. No fresh training or final-test evaluation was performed for this cleanup.

## What is deliberately not on GitHub
Raw and derived datasets, participant-level predictions/split records, video derivatives, private workspace/chat memory, historical binary checkpoints, the Python environment and runtime caches are excluded. The user requested local deletion after verifying remote preservation. Those excluded local artifacts are not recoverable by cloning this repository.

The published runtime JSON parameters survive, but resuming historical research requires downloading licensed source datasets and rebuilding caches/environments. Third-party MediaPipe weights are obtained separately using the existing downloader.

## Restore later
Clone the repository and follow README.md. Use main for the D81 shutdown snapshot or explicitly check out the archive branch for D82/D83. Neither branch claims completed physical acceptance or an untouched final test.
