# Local data directory

Dataset files are obtained separately and are not included in Git. See [Data sources](../docs/DATA_SOURCES.md).

- `raw/<source>/`: downloaded archives, source metadata and extracted assets.
- `interim/`: temporary pose caches and software-test fixtures.
- `processed/`: derived model features.
- `manifests/`: local sample, quality, provenance and split records.

Only this README is public. Images, videos, NumPy arrays, annotations, participant-level manifests and split records stay local. No custom camera training collection is part of the project. Missing form labels stay unknown; unresolved participant overlap must not become an unsupported person-independent evaluation claim.
