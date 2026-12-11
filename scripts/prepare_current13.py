"""Unify current-RGB videos and source repetition units for all 13 exercises."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.data.current13 import rgb_repetition_windows, validate_current13
from ai_fitness_coach.data.repetition_core import validate_core_index
from ai_fitness_coach.data.pose_cache import sha256, cache_lock
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.world import load_config

CONFIG = 'configs/current13_pipeline.json'
OUT = ROOT / 'results/current13_preparation'


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def source_annotations(config):
    with (ROOT / config['rehab26_segmentation']).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter=';'))
    text = (ROOT / config['rehab26_semantics']).read_text(encoding='utf-8')
    if '0-based' not in text or 'refer to the 30 FPS videos' not in text:
        raise ValueError('Published video-index semantics not confirmed')
    if not config['official_row_i_corresponds_to_video_frame_i'] or not config['trailing_video_without_skeleton_allowed']:
        raise ValueError('Explicit source semantics resolution required')
    for row in rows:
        if row['correctness_score'] not in {'1', '5'} or row['exercise_id'] not in {'1', '6', '7'}:
            raise ValueError('Unexpected source label')
    return rows


def preview():
    config = read(CONFIG)
    annotations = source_annotations(config)
    seven = read(config['seven_index']); validate_bag_index(seven)
    core = read(config['rehab24_core_index']); validate_core_index(core)
    manifest_path = ROOT / 'data/manifests/rehab26_rgb_videos.csv'
    with manifest_path.open(encoding='utf-8') as stream:
        manifest = list(csv.DictReader(stream))
    views = Counter()
    for r in manifest:
        if r['source_partition'] == 'test': continue
        record_id = Path(r['local_path']).stem.rsplit('_cam', 1)[0]
        views[r['source_partition']] += sum(a['video_id'] == record_id for a in annotations)
    result = dict(schema='current13_preparation_preflight_v1', all_13_required=True,
                  seven_source_units=len(seven['bags']), rehab24_conditional_source_units=len(core['bags']),
                  rehab26_expected_repetition_views=dict(views),
                  published_RGB_annotation_semantics_verified=True, source_unit_labels_preserved=True,
                  final_test_arrays_opened=0, ready_for_training=False,
                  required_completed_RGB=dict(train=27, validation=9),
                  global_person_independence_verified=False, runtime_activation_allowed=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


def build():
    config = read(CONFIG)
    annotations = source_annotations(config)
    # Validate scope and full completion before loading ANY coordinate features.
    train = read('results/rehab26_current_rgb/latest.json')
    val = read('results/rehab26_validation_rgb/latest.json')
    if (train['run_id'] != config['train_rgb_run'] or train['completed_videos'] != 27
            or train['status'] != 'complete_TRAIN_preprocessing_not_training_approval'
            or val['completed_videos'] != 9 or val['status'] != 'complete_source_validation_preprocessing_not_model_acceptance'):
        raise ValueError('Complete 27 TRAIN and 9 source-validation RGB videos first')
    seven = read(config['seven_index']); validate_bag_index(seven)
    core = read(config['rehab24_core_index']); validate_core_index(core)
    records = [dict(r, source_domain='current_rgb_full_world') for parent in [seven, core] for r in parent['recordings']]
    bags = [dict(b, source_domain='current_rgb_full_world') for parent in [seven, core] for b in parent['bags']]
    paths = [CONFIG, config['seven_index'], config['rehab24_core_index'], config['rehab26_segmentation'],
             config['rehab26_semantics'], 'data/manifests/rehab26_rgb_videos.csv',
             'results/g6_group_review/source_local_proposals.csv', 'configs/features.json',
             'results/rehab26_alignment_resolution/latest.json',
             'scripts/prepare_current13.py', 'src/ai_fitness_coach/data/current13.py']
    for parent, base in [(train, 'results/rehab26_current_rgb'), (val, 'results/rehab26_validation_rgb')]:
        paths.append(f"{base}/{parent['run_id']}/summary.json")
        for path, digest in parent['provenance_sha256'].items():
            if sha256(ROOT / path) != digest:
                raise ValueError('RGB extraction dependency changed: ' + path)
        for row in parent['records']:
            if row['partition'] not in {'train', 'validation'} or row['source_id'] != 'rehab26':
                raise ValueError('Holdout/source not allowed')
            rec = dict(row, frames=row['feature_frames'], class_index=CATALOG_IDS.index(row['exercise_id']),
                       annotation_transfer_allowed=True, annotation_transfer_basis='published_native_RGB_frame_semantics')
            records.append(rec)
            path = ROOT / row['feature_path']
            if sha256(path) != row['feature_sha256']:
                raise ValueError('Changed current RGB features')
            x = np.load(path, mmap_mode='r', allow_pickle=False)
            if x.shape != (rec['frames'], 314) or x.dtype != np.float32:
                raise ValueError('Wrong current feature grid')
            metadata = json.loads(path.with_suffix('.json').read_text())
            if metadata['signature']['settings'] != load_config() or metadata['signature']['pose_cache_sha256'] != row['pose_cache_sha256']:
                raise ValueError('Feature encoder or source pose signature mismatch')
            recording_id = Path(row['source_path']).stem.rsplit('_cam', 1)[0]
            relevant = [a for a in annotations if a['video_id'] == recording_id]
            if not relevant: raise ValueError('Source recording has no repetition annotations')
            for a in relevant:
                first, last = int(a['first_frame']), int(a['last_frame'])
                physical = f'rehab26:{recording_id}:{first}:{last}'
                if ('rehab26:' + a['person'] != row['subject_id']
                        or {'1': 'E10', '6': 'E01', '7': 'E13'}[a['exercise_id']] != row['exercise_id']):
                    raise ValueError('Source identity/exercise annotation mismatch')
                bags.append(dict(rec, bag_id=row['source_path'] + '::' + physical, physical_rep_id=physical,
                                 annotation_unit='repetition', form_target={'1': 0, '5': 1}[a['correctness_score']],
                                 source_first_frame=first, source_last_frame=last,
                                 source_annotation_space='native_RGB_30fps_0_based_inclusive',
                                 person_orientation=int(a['person_orientation']), source_subtype=a['exercise_subtype'],
                                 source_error_code=a['error_description'],
                                 windows=rgb_repetition_windows(x, rec['native_frames'], first, last, config)))
    index = dict(schema='current13_conditional_bag_index_v1', class_schema_version=3, catalog_ids=list(CATALOG_IDS),
                 supported_exercise_ids=list(CATALOG_IDS), source_domain='current_rgb_full_world',
                 recordings=records, bags=bags, settings=config, feature_config=load_config(),
                 runtime_activation_allowed=False, global_person_independence_verified=False,
                 rehab24_exact_boundaries_verified=False, test_arrays_opened=0,
                 provenance_sha256={p: sha256(ROOT / p) for p in paths},
                 limits=['Conditional source-validation research, not globally person-independent accuracy',
                         'Seven form labels are video-level; REHAB24 uses conditional common interiors',
                         'REHAB26 published boundaries refer to RGB; trailing skeleton truncation does not shift native frame indexes',
                         'No source-level target is invented for individual frames; no live runtime activation'])
    validation = validate_current13(index)
    cells = []
    for p in ['train', 'validation']:
        for e in CATALOG_IDS:
            group = [b for b in bags if b['partition'] == p and b['exercise_id'] == e]
            cells.append(dict(partition=p, exercise_id=e, references=len(group), usable=sum(bool(b['windows']) for b in group),
                              correct=sum(bool(b['windows']) and b['form_target'] == 0 for b in group),
                              incorrect=sum(bool(b['windows']) and b['form_target'] == 1 for b in group)))
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    with cache_lock(OUT):
        folder = OUT / run_id; folder.mkdir()
        (folder / 'index.json').write_text(json.dumps(index, indent=2), encoding='utf-8')
        summary = dict(run_id=run_id, status='conditional_current13_supervised_index_ready', **validation,
                       cells=cells, runtime_activation_allowed=False, final_test_evaluated=False)
        (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        temporary = OUT / 'latest.partial'
        temporary.write_text(json.dumps(dict(run_id=run_id, index_path=(folder / 'index.json').relative_to(ROOT).as_posix(),
                                            summary_path=(folder / 'summary.json').relative_to(ROOT).as_posix())), encoding='utf-8')
        temporary.replace(OUT / 'latest.json')
    print(json.dumps(summary))
    return folder / 'index.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    preview() if args.preview else build()
