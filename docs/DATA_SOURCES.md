# Data sources

Development was discontinued on 11 December 2026. This page preserves source provenance and restrictions; it is not a pending download plan. Source access and terms may change.

Only free, directly accessible existing sources are in the project plan. A free platform account is acceptable. No custom camera training collection, paid data or approval-dependent source is required. The application may be tested live without converting those tests into training recordings.

| Source | Official link / DOI | Labels used in the plan |
|---|---|---|
| Seven Fitness Exercises V3 | [Mendeley V3](https://data.mendeley.com/datasets/kgbb3yn47p/3), DOI `10.17632/kgbb3yn47p.3` | Exercise and video-level good/bad form; no supplied repetition boundaries in the selected archive |
| REHAB24-6 | [Zenodo](https://zenodo.org/records/13305826), DOI `10.5281/zenodo.13305826` | Repetition intervals and correct/incorrect labels; source subtype, camera and participant metadata |
| REHAB26-ViewAngles | [Zenodo](https://zenodo.org/records/23018128), DOI `10.5281/zenodo.23018128` | Repetition intervals, form, error types and camera orientation; separate pixel/image and world pose arrays |
| Sitting Posture Classification V2 | [Roboflow V2](https://universe.roboflow.com/dataset-sqm0h/sitting-posture-ezkda/dataset/2) | `goodposture`, `forwardbadposture`, `backwardbadposture`; image classification |

Source license declarations are recorded in `configs/datasets.json`. Read the official terms before use, including the academic/non-commercial conditions of the REHAB sources. No dataset license is replaced by this repository's settings.

## External evaluation only (D80)

| Source | Official link | Use |
|---|---|---|
| UL-RED (University of Liverpool) | [datacat 2729](https://datacat.liverpool.ac.uk/2729/), CC BY 4.0 | Counter check only (published 1/3 repetition counts; E03, E07, E10, E11, E01 variant). Never used for training or selection. See `configs/evaluation_datasets.json`. |

Evaluated and not added (D80): MM-Fit (label file licence unstated), UI-PRMD (official page 404), EC3D / RepCount-A / Countix / Penn Action (licence unstated), Fitness-AQA / FLEX (request form), QEVD (no repetition counts), InfiniteRep (unreachable). IRDS (CC BY 4.0) noted as a possible E10 form source.

## Exercise mapping

| Exercise | Candidate sources |
|---|---|
| Bodyweight Squat | Seven, REHAB24, REHAB26 |
| Push-up | Seven |
| Alternating Dumbbell Biceps Curl | Seven |
| Dumbbell Shoulder Press | Seven |
| Bent-over Dumbbell Row | Seven |
| Overhead Triceps Extension | Seven |
| Dumbbell Side Bend | Seven |
| Incline Push-up | REHAB24 |
| Stationary Lunge | REHAB24 |
| Standing Arm Abduction | REHAB24, REHAB26 |
| Standing Leg Abduction | REHAB24 |
| Arm V-W | REHAB24 |
| Standing Shoulder Extension | REHAB26 |

Keep source variants distinct: standard and incline push-up are different classes; right-arm rehabilitation movements are not relabeled as bilateral dumbbell exercises.

## Local files, never distributed with Git

- Seven: use one archive layout, initially the subject-wise layout; other layouts may contain the same videos.
- REHAB24: RGB `videos.zip` with `Segmentation.csv`, `Segmentation.txt` and the published joint-name metadata.
- REHAB26: initially `jointSequences-mediapipe.zip`, `Segmentation.csv`, `Segmentation.txt`, `Error_types.csv` and `joint_names.txt`. Some later experiments also use locally prepared RGB videos; raw media remain excluded from Git.
- Sitting: V2 **Folder Structure** classification export is supported. It is a different source from similarly named keypoint-detection datasets. Do not combine two export formats of the same images as independent data.

Place local sources under `data/raw/<source>/archives`, `metadata` and `extracted`. Derived manifests and features also stay local. The repository includes only a public download-plan example and source descriptions, not records or annotations.

## Audit findings and open gates

The initial automated audit covered 1,172 RGB videos, 90 pose arrays and 1,595 posture images. Identical videos with contradictory form/exercise labels were found in Seven; the candidate gate separates all conflicting copies and redundant exact duplicates. All 13 exercises still have source assets.

Some REHAB24 repetition endpoints require index/length clarification. The posture source also has uncertain labels and near-duplicate candidates across its provided splits. Source IDs alone do not resolve participant overlap between the two REHAB datasets. These are unresolved data-quality limits. Development validation metrics are reported in [PUBLIC_STATUS](PUBLIC_STATUS.md); no untouched final-test accuracy or global cross-source participant independence is claimed.

Detailed local records, audit previews and per-participant/per-file manifests are deliberately excluded from this public repository.
