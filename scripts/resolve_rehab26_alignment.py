"""Resolve index semantics from published metadata, without inventing time warps."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_rehab26_rgb as prep
from prepare_current13 import source_annotations


def resolve():
    config = json.loads((prep.ROOT / 'configs/current13_pipeline.json').read_text())
    annotations = source_annotations(config)
    train = json.loads((prep.REPORT / 'plan.json').read_text())
    validation = json.loads((prep.ROOT / 'results/rehab26_validation_rgb/plan.json').read_text())
    arrays = {r['local_path']: r for r in prep.read_csv('results/g4_data_audit/pose_array_manifest.csv')}
    records = []
    for row in train['rows'] + validation['rows']:
        path = Path(row['local_path'])
        recording_id = path.stem.rsplit('_cam', 1)[0]
        legacy = f'data/raw/rehab26/extracted/mediapipe/{path.parent.name}/{path.stem}_3d.npy'
        old_frames = int(arrays[legacy]['frames'])
        refs = [r for r in annotations if r['video_id'] == recording_id]
        if not refs or not all(0 <= int(r['first_frame']) <= int(r['last_frame']) < old_frames <= row['frames'] for r in refs):
            raise ValueError('Published repetition bounds not within shared prefix: ' + str(path))
        records.append(dict(source_path=row['local_path'], source_partition=row['source_partition'],
                            RGB_frames=row['frames'], legacy_frames=old_frames,
                            trailing_RGB_frames=row['frames'] - old_frames,
                            source_repetition_views=len(refs), all_boundaries_within_shared_prefix=True))
    result = dict(schema='rehab26_published_native_alignment_resolution_v1',
                  status='published_RGB_native_frame_semantics_confirmed', source_url=config['official_source'],
                  local_semantics_path=config['rehab26_semantics'], local_semantics_sha256=prep.sha256(prep.ROOT / config['rehab26_semantics']),
                  segmentation_sha256=prep.sha256(prep.ROOT / config['rehab26_segmentation']),
                  records=records, checked_views=len(records),
                  source_annotation_views=sum(r['source_repetition_views'] for r in records),
                  native_index_semantics_source_verified=True, annotation_transfer_to_verified_RGB_cache_allowed=True,
                  measured_anatomical_accuracy_verified=False, global_pose_domain_equivalence_verified=False,
                  runtime_activation_allowed=False, test_videos_or_arrays_opened=0,
                  limitation='Timing semantics are publisher-specified, not a new empirical synchronization or anatomical accuracy test',
                  supersedes='D70 count mismatch alone cannot imply index shift; published arrays are a video prefix',
                  provenance_sha256={p: prep.sha256(prep.ROOT / p) for p in [
                      'scripts/resolve_rehab26_alignment.py', 'configs/current13_pipeline.json',
                      'results/rehab26_current_rgb/plan.json', 'results/rehab26_validation_rgb/plan.json',
                      'results/g4_data_audit/pose_array_manifest.csv']})
    destination = prep.ROOT / 'results/rehab26_alignment_resolution'
    prep.atomic_json(destination / 'latest.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ['records', 'provenance_sha256']}))


if __name__ == '__main__':
    resolve()
