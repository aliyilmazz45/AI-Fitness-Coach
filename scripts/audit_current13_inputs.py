"""Audit existing source inputs while the separate RGB writer continues.

Only atomically completed current features and the historical train/validation
feature inventories are read. Never opens test coordinate files or fits a model.
"""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.data.repetition_core import validate_core_index
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.world import load_config
from ai_fitness_coach.analysis.job_health import inspect_job


def audit():
    config_path = ROOT / 'configs/current13_pipeline.json'
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    current = inspect_job(ROOT / 'results/rehab26_current_rgb')
    parent_paths = [config['seven_index'], config['rehab24_core_index']]
    parents = [json.loads((ROOT / p).read_text()) for p in parent_paths]
    validate_bag_index(parents[0]); validate_core_index(parents[1])
    settings = load_config()
    spec = current['report']['extractor']
    checked = []
    for parent in parents:
        for row in parent['recordings']:
            if row['partition'] not in {'train', 'validation'}:
                raise ValueError('Test source cannot enter upstream audit')
            path = ROOT / row['feature_path']
            if sha256(path) != row['feature_sha256']:
                raise ValueError('Historical feature changed: ' + row['feature_path'])
            metadata = json.loads(path.with_suffix('.json').read_text())
            signature = metadata['signature']
            if (signature['settings'] != settings or signature['pose_extractor'] != spec
                    or signature['source_sha256'] != row['source_sha256']):
                raise ValueError('Historical/current extractor or schema mismatch: ' + row['source_path'])
            x = np.load(path, mmap_mode='r', allow_pickle=False)
            if x.shape != (row['frames'], 314) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError('Historical feature array invalid')
            checked.append(dict(source_id=row['source_id'], partition=row['partition'], exercise_id=row['exercise_id']))
    current_checked = []
    for row in current['report']['records']:
        path = ROOT / row['feature_path']
        if sha256(path) != row['feature_sha256']: raise ValueError('Completed current feature changed')
        x = np.load(path, mmap_mode='r', allow_pickle=False)
        if x.shape != (row['feature_frames'], 314) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError('Completed current feature array invalid')
        current_checked.append(dict(source_id='rehab26', partition='train', exercise_id=row['exercise_id']))
    coverage = set(r['exercise_id'] for r in checked + current_checked)
    form_labels = {}
    for partition in ['train', 'validation']:
        for exercise in CATALOG_IDS:
            targets = {b['form_target'] for parent in parents for b in parent['bags']
                       if b['partition'] == partition and b['exercise_id'] == exercise and b['windows']}
            if targets: form_labels[partition + ':' + exercise] = sorted(targets)
    if config_path.read_bytes() != config_bytes:
        raise RuntimeError('Protocol changed during audit; rerun against a consistent snapshot')
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),
                  status='upstream_feature_compatibility_verified_not_training_accuracy',
                  historical_recordings_verified=len(checked), completed_current_recordings_verified=len(current_checked),
                  by_source_partition=dict(Counter(r['source_id'] + ':' + r['partition'] for r in checked + current_checked)),
                  current_training_exercise_coverage=sorted(coverage), all_13_have_existing_current_RGB=coverage == set(CATALOG_IDS),
                  parent_source_form_labels=form_labels, same_Full_extractor_signature=True,
                  feature_schema='world_torso_v1', final_test_coordinate_arrays_opened=0,
                  pending='Remaining 27 TRAIN / 9 validation preprocessing and the actual comparison; no new fit performed',
                  config_sha256=sha256(config_path), parent_index_sha256={p: sha256(ROOT / p) for p in parent_paths},
                  verifier_sha256=sha256(Path(__file__)), global_person_independence_verified=False,
                  runtime_activation_allowed=False)
    out = ROOT / 'results/current13_recovery/upstream_inputs_audit.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__': audit()
