"""Frozen conditional-validation stage, only after the 27 TRAIN videos finish."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
from time import perf_counter
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_rehab26_rgb as prep
from ai_fitness_coach.data.pose_cache import cache_lock, cache_key, extract_video, sha256, ExtractionStopped

ROOT = prep.ROOT
REPORT = ROOT / 'results/rehab26_validation_rgb'


def build_plan():
    config = json.loads((ROOT / 'configs/current13_pipeline.json').read_text())
    manifest = prep.read_csv('data/manifests/rehab26_rgb_videos.csv')
    roles = {r['local_path']: r for r in prep.read_csv('results/g6_group_review/source_local_proposals.csv')}
    rows = []
    for row in manifest:
        if row['source_partition'] != 'validation':
            continue  # Test video paths/coordinates are never opened.
        path = Path(row['local_path'])
        legacy = f'data/raw/rehab26/extracted/mediapipe/{path.parent.name}/{path.stem}_3d.npy'
        role = roles[legacy]
        if role['proposed_partition'] != 'validation' or role['class_id'] != row['exercise_id']:
            raise ValueError('Source validation role changed')
        if not (ROOT / path).resolve().is_relative_to((ROOT / 'data/raw/rehab26/extracted/videos').resolve()):
            raise ValueError('Unexpected raw path')
        cap = prep.cv2.VideoCapture(str(ROOT / path))
        try:
            if not cap.isOpened(): raise ValueError('Cannot open validation RGB header')
            frames = int(cap.get(prep.cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(prep.cv2.CAP_PROP_FPS))
            width, height = int(cap.get(prep.cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(prep.cv2.CAP_PROP_FRAME_HEIGHT))
            if frames <= 0 or abs(fps - 30.) > 1e-7 or min(width, height) <= 0:
                raise ValueError('Invalid 30 FPS validation video geometry')
            rows.append(dict(row, frames=frames, fps=fps, width=width, height=height,
                             partition='validation', subject_id=row['source_subject_group'],
                             capture_group_id='rehab26:' + path.stem.rsplit('_cam', 1)[0]))
        finally:
            cap.release()
    if len(rows) != 9 or len({r['subject_id'] for r in rows}) != 1:
        raise ValueError('Expected nine source-validation views from one participant')
    files = ['configs/current13_pipeline.json', 'scripts/prepare_rehab26_validation_rgb.py', *prep.INPUTS]
    return dict(rows=rows, candidate_videos=9, candidate_frames=sum(r['frames'] for r in rows),
                provenance_sha256={p: sha256(ROOT / p) for p in files},
                test_videos_opened=0, training_rgb_required_run=config['train_rgb_run'],
                global_person_independence_verified=False, runtime_activation_allowed=False)


def run(plan_only=False):
    plan = build_plan()
    if plan_only:
        prep.atomic_json(REPORT / 'plan.json', plan)
        print(json.dumps({k: v for k, v in plan.items() if k not in ['rows', 'provenance_sha256']}))
        return 0
    parent = json.loads((prep.REPORT / 'latest.json').read_text())
    if parent['run_id'] != plan['training_rgb_required_run'] or parent['status'] != 'complete_TRAIN_preprocessing_not_training_approval' or parent['completed_videos'] != 27:
        raise ValueError('Finish the frozen TRAIN RGB run before validation preprocessing')
    config = json.loads((ROOT / 'configs/current13_pipeline.json').read_text())
    spec = prep.extractor_spec(ROOT / 'models/pose_landmarker_full.task')
    settings = prep.load_config()
    profiles = {r['id']: r for r in json.loads((ROOT / 'configs/exercises.json').read_text())['exercises']}
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    folder = REPORT / run_id
    started = perf_counter()
    last_save = started
    report = dict(run_id=run_id, status='running', records=[], completed_videos=0,
                  candidate_videos=9, active_source=None, extractor=spec, validation_arrays_opened=0,
                  test_arrays_opened=0, new_model_fits=0, runtime_activation_allowed=False,
                  provenance_sha256=plan['provenance_sha256'])

    def save():
        report['completed_videos'] = len(report['records'])
        report['elapsed_s'] = round(perf_counter() - started, 3)
        prep.atomic_json(folder / 'summary.json', report)
        prep.atomic_json(REPORT / 'latest.json', report)

    def stop():
        nonlocal last_save
        if perf_counter() - last_save >= 15:
            save()
            last_save = perf_counter()
        return (REPORT / 'STOP').exists() or (ROOT / 'results/current13_pipeline/STOP').exists() or perf_counter() - started >= config['validation_extraction_budget_s']

    with cache_lock(REPORT), cache_lock(prep.CACHE), cache_lock(prep.FEATURES):
        prep.atomic_json(folder / 'plan.json', plan)
        save()
        try:
            from ai_fitness_coach.pose.landmarker import PoseEstimator
            for row in plan['rows']:
                report['active_source'] = row['local_path']
                save()
                target = prep.CACHE / (cache_key(row['sha256'], spec) + '.npz')
                if target.exists(): prep.validate_cache(target, target.stem, row, spec)
                result = extract_video(ROOT / row['local_path'], row, target, spec,
                                       lambda: PoseEstimator(ROOT / 'models/pose_landmarker_full.task'), should_stop=stop)
                report['records'].append(dict(source_id='rehab26', source_path=row['local_path'],
                    source_sha256=row['sha256'], exercise_id=row['exercise_id'], partition='validation',
                    subject_id=row['subject_id'], capture_group_id=row['capture_group_id'],
                    pose_cache_path=target.relative_to(ROOT).as_posix(), pose_cache_sha256=sha256(target),
                    extraction=result, **prep.features(row, target, spec, settings, profiles[row['exercise_id']])))
                save()
                print(json.dumps(dict(completed=report['completed_videos'], source=row['local_path'])), flush=True)
            report['status'] = 'complete_source_validation_preprocessing_not_model_acceptance'
            code = 0
        except (ExtractionStopped, KeyboardInterrupt) as exc:
            report.update(status='stopped_resumable', error=str(exc)); code = 2
        except Exception as exc:
            report.update(status='failed_resumable', error_type=type(exc).__name__, error=str(exc)); code = 1
        finally:
            report['active_source'] = None
            save()
        return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan-only', action='store_true')
    raise SystemExit(run(parser.parse_args().plan_only))
