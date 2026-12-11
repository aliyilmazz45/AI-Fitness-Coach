"""Separate, resumable TRAIN-only REHAB26 RGB pose and feature inventory.

Never changes the historical RGB/legacy indexes, fits a model, or opens holdouts.
The existing native-frame extractor and live-compatible feature encoder are reused.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import cv2
import numpy as np
from ai_fitness_coach.data.pose_cache import (
    BYTES_PER_FRAME, ExtractionStopped, cache_key, cache_lock, extract_video, sha256, validate_cache,
)
from ai_fitness_coach.features.batch import encode_sequence_batch
from ai_fitness_coach.features.quality import JOINT_INDEX
from ai_fitness_coach.features.world import causal_resample, load_config
from extract_pose_cache import atomic_json, extractor_spec

REPORT = ROOT / 'results/rehab26_current_rgb'
CACHE = ROOT / 'data/interim/rehab26_current_rgb/pose'
FEATURES = ROOT / 'data/interim/rehab26_current_rgb/features'
STOP = REPORT / 'STOP'
INPUTS = ['scripts/prepare_rehab26_rgb.py', 'data/manifests/rehab26_rgb_videos.csv',
          'results/g6_group_review/source_local_proposals.csv',
          'results/g4_data_audit/pose_array_manifest.csv',
          'results/g4_data_audit/repetition_view_manifest.csv', 'configs/features.json',
          'configs/exercises.json', 'src/ai_fitness_coach/features/batch.py',
          'src/ai_fitness_coach/features/world.py', 'src/ai_fitness_coach/pose/landmarker.py',
          'src/ai_fitness_coach/data/pose_cache.py', 'scripts/extract_pose_cache.py']


def read_csv(path):
    with (ROOT / path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def train_queue(manifest, roles, arrays):
    """Only metadata is inspected for holdouts; their videos/arrays stay unopened."""
    role_map = {r['local_path']: r for r in roles}
    array_map = {r['local_path']: r for r in arrays if r['coordinate_space'] == 'world_xyz'}
    if len(manifest) != 45 or Counter(r['source_partition'] for r in manifest) != Counter(train=27, validation=9, test=9):
        raise ValueError('Expected frozen 45-video 27/9/9 source manifest')
    selected = []
    for row in manifest:
        path = Path(row['local_path'])
        legacy = f'data/raw/rehab26/extracted/mediapipe/{path.parent.name}/{path.stem}_3d.npy'
        original = role_map[legacy]
        audit = array_map[legacy]
        if (row['source_id'] != 'rehab26' or original['source_id'] != 'rehab26'
                or original['proposed_partition'] != row['source_partition']
                or original['class_id'] != row['exercise_id'] or audit['exercise_id'] != row['exercise_id']
                or audit['subject_id'] != row['source_subject_group']):
            raise ValueError('Manifest role/class/subject mismatch')
        resolved = (ROOT / path).resolve()
        if path.suffix != '.mp4' or not resolved.is_relative_to((ROOT / 'data/raw/rehab26/extracted/videos').resolve()):
            raise ValueError('Unexpected raw video location')
        if row['source_partition'] != 'train':
            continue
        selected.append(dict(row, legacy_source_path=legacy, expected_frames=int(audit['frames']),
                             capture_group_id=audit['capture_group_id']))
    if len({r['local_path'] for r in selected}) != 27 or len({r['source_subject_group'] for r in selected}) != 3:
        raise ValueError('Expected unique TRAIN views from three source participants')
    return sorted(selected, key=lambda r: (r['expected_frames'], r['local_path']))


def check_intervals(refs, row):
    relevant = [r for r in refs if r['source_id'] == 'rehab26' and r['local_path'] == row['legacy_source_path']]
    if not relevant or any(r['frame_indexing'] != '0_based_inclusive' or r['interval_check'] != 'in_bounds'
                           or not 0 <= int(r['first_frame']) <= int(r['last_frame']) < row['expected_frames'] for r in relevant):
        raise ValueError('Unverified/out-of-bounds source repetition intervals')
    return dict(source_reference_views=len(relevant), frame_indexing='0_based_inclusive',
                frame_indexing_domain='legacy_array_only_RGB_alignment_unverified',
                transfer_to_RGB_allowed=False,
                first_source_boundary=min(int(r['first_frame']) for r in relevant),
                last_source_boundary=max(int(r['last_frame']) for r in relevant),
                labels_assigned=False, repetition_ground_truth_invented=False)


def plan():
    queue = train_queue(read_csv(INPUTS[1]), read_csv(INPUTS[2]), read_csv(INPUTS[3]))
    refs = read_csv(INPUTS[4])
    for row in queue:
        row['interval_audit'] = check_intervals(refs, row)
        cap = cv2.VideoCapture(str(ROOT / row['local_path']))
        try:
            if not cap.isOpened():
                raise ValueError('Cannot open TRAIN video header')
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if frames <= 0 or not np.isclose(fps, 30., rtol=1e-7) or min(width, height) <= 0:
                raise ValueError('Invalid RGB frame geometry/FPS')
            row.update(frames=frames, fps=fps, width=width, height=height,
                       legacy_frame_count=int(row['expected_frames']),
                       legacy_frame_count_matches_RGB=frames == row['expected_frames'],
                       RGB_minus_legacy_frames=frames - row['expected_frames'],
                       RGB_legacy_temporal_alignment_verified=False)
        finally:
            cap.release()
    return dict(schema='rehab26_current_rgb_train_v1', rows=queue, candidate_videos=27,
                candidate_frames=sum(r['frames'] for r in queue),
                by_exercise=dict(Counter(r['exercise_id'] for r in queue)),
                source_participants=sorted({r['source_subject_group'] for r in queue}),
                provenance_sha256={p: sha256(ROOT / p) for p in INPUTS},
                source_registry_sha256=sha256(ROOT / 'results/source_model_registry.json'),
                legacy_RGB_frame_count_matches=sum(r['legacy_frame_count_matches_RGB'] for r in queue),
                legacy_RGB_temporal_alignment_verified=False, annotation_transfer_allowed=False,
                validation_videos_opened=0, test_videos_opened=0, legacy_coordinate_arrays_opened=0,
                training_approved=False, domain_equivalence_verified=False, runtime_activation_allowed=False)


def features(row, pose_path, spec, settings, profile):
    key = cache_key(row['sha256'], spec)
    validate_cache(pose_path, key, row, spec)
    signature = dict(schema='rgb_temporal_features_v1', pose_cache_key=key, pose_cache_sha256=sha256(pose_path),
                     source_sha256=row['sha256'], pose_extractor=spec, settings=settings,
                     encoder_sha256=sha256(ROOT / INPUTS[8]), batch_sha256=sha256(ROOT / INPUTS[7]))
    feature_key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    target = FEATURES / (feature_key + '.npy')
    meta_path = target.with_suffix('.json')
    with np.load(pose_path, allow_pickle=False) as poses:
        world, times = poses['world_landmarks'], poses['timestamps_s']
        native = encode_sequence_batch(world, times, coordinate_space='world_xyz',
                                       visibility=settings['visibility'], max_gap_s=settings['max_gap_s'])
        x, _, _ = causal_resample(native, times, target_hz=settings['target_hz'], max_age_s=settings['max_resample_age_s'])
        chains = {name: [JOINT_INDEX[n] for n in names] for name, names in profile['measurement_joint_sets'].items()}
        visible = np.isfinite(world).all(2) & (world[:, :, 3] >= settings['visibility'])
        quality = dict(pose_detected_frames=int(poses['pose_detected'].sum()),
                       normalization_valid_frames=int(native[:, 313].sum()),
                       required_chain_visible_frames={k: int(visible[:, js].all(1).sum()) for k, js in chains.items()})
    if target.exists():
        metadata = json.loads(meta_path.read_text())
        if metadata['signature'] != signature or sha256(target) != metadata['feature_sha256']:
            raise ValueError('Feature provenance mismatch; existing output preserved')
        previous = np.load(target, allow_pickle=False)
        if not np.array_equal(previous, x):
            raise ValueError('Replayed features differ; existing output preserved')
    else:
        temporary = target.with_suffix('.partial')
        with temporary.open('wb') as stream:
            np.save(stream, x, allow_pickle=False)
        temporary.replace(target)
        atomic_json(meta_path, dict(signature=signature, feature_sha256=sha256(target), feature_frames=len(x)))
    return dict(feature_path=target.relative_to(ROOT).as_posix(), feature_sha256=sha256(target),
                feature_frames=len(x), native_frames=len(world), quality=quality,
                source_domain='current_rgb_full_world', training_approved=False)


def run(args):
    if args.time_budget_s <= 0 or not np.isfinite(args.time_budget_s) or not 1 <= args.limit <= 27:
        raise ValueError('Invalid extraction budget')
    if args.plan_only:
        p = plan()
        atomic_json(REPORT / 'plan.json', p)
        print(json.dumps({k: v for k, v in p.items() if k not in ['rows', 'provenance_sha256']}))
        return 0
    with cache_lock(REPORT):
        if STOP.exists():
            raise RuntimeError('STOP exists; review before resuming')
        p = plan()
        if shutil.disk_usage(ROOT).free < 2 * 2**30 + p['candidate_frames'] * (BYTES_PER_FRAME + 314 * 4) * 2:
            raise OSError('Insufficient conservative disk reserve')
        spec = extractor_spec(ROOT / 'models/pose_landmarker_full.task')
        settings = load_config()
        profiles = {r['id']: r for r in json.loads((ROOT / 'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
        folder = REPORT / run_id
        atomic_json(folder / 'plan.json', p)
        started = last_save = perf_counter()
        report = dict(run_id=run_id, status='running', extractor=spec, candidate_videos=27,
                      candidate_frames=p['candidate_frames'], completed_videos=0, completed_native_frames=0,
                      records=[], active_source=None, new_model_fits=0, validation_arrays_opened=0,
                      test_arrays_opened=0, new_camera_data=False, domain_equivalence_verified=False,
                      runtime_activation_allowed=False, source_registry_sha256=p['source_registry_sha256'],
                      provenance_sha256=p['provenance_sha256'])

        def save():
            report['elapsed_s'] = round(perf_counter() - started, 3)
            report['completed_videos'] = len(report['records'])
            report['completed_native_frames'] = sum(r['native_frames'] for r in report['records'])
            atomic_json(folder / 'summary.json', report)
            atomic_json(REPORT / 'latest.json', report)

        def stop():
            nonlocal last_save
            report['active_frame_checks'] = report.get('active_frame_checks', 0) + 1
            if perf_counter() - last_save >= 15:
                save()
                last_save = perf_counter()
            return STOP.exists() or perf_counter() - started >= args.time_budget_s

        CACHE.mkdir(parents=True, exist_ok=True)
        FEATURES.mkdir(parents=True, exist_ok=True)
        from ai_fitness_coach.pose.landmarker import PoseEstimator
        save()
        try:
            with cache_lock(CACHE), cache_lock(FEATURES):
                for row in p['rows'][:args.limit]:
                    report.update(active_source=row['local_path'], active_frame_checks=0)
                    save()
                    if stop():
                        raise ExtractionStopped('Budget or STOP reached')
                    target = CACHE / (cache_key(row['sha256'], spec) + '.npz')
                    if target.exists():
                        validate_cache(target, target.stem, row, spec)  # Never replace an invalid historical output.
                    result = extract_video(ROOT / row['local_path'], row, target, spec,
                                           lambda: PoseEstimator(ROOT / 'models/pose_landmarker_full.task'), should_stop=stop)
                    record = dict(source_id='rehab26', source_path=row['local_path'], exercise_id=row['exercise_id'],
                                  partition='train', subject_id=row['source_subject_group'], capture_group_id=row['capture_group_id'],
                                  source_sha256=row['sha256'], pose_cache_path=target.relative_to(ROOT).as_posix(),
                                  pose_cache_sha256=sha256(target), extraction=result, interval_audit=row['interval_audit'],
                                  legacy_frame_count=row['legacy_frame_count'],
                                  RGB_minus_legacy_frames=row['RGB_minus_legacy_frames'],
                                  RGB_legacy_temporal_alignment_verified=False, annotation_transfer_allowed=False,
                                  **features(row, target, spec, settings, profiles[row['exercise_id']]))
                    report['records'].append(record)
                    save()
                    print(json.dumps(dict(completed=report['completed_videos'], total=27, source=row['local_path'], **result)), flush=True)
            report['status'] = 'complete_TRAIN_preprocessing_not_training_approval' if args.limit == 27 else 'complete_selected_batch_not_full_TRAIN'
            code = 0
        except (ExtractionStopped, KeyboardInterrupt) as exc:
            report.update(status='stopped_resumable', error=str(exc))
            code = 2
        except Exception as exc:
            report.update(status='failed_resumable', error_type=type(exc).__name__, error=str(exc))
            code = 1
        finally:
            report['active_source'] = None
            save()
        return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--limit', type=int, default=27)
    parser.add_argument('--time-budget-s', type=float, default=43200)
    raise SystemExit(run(parser.parse_args()))
