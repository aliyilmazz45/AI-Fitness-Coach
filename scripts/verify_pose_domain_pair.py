"""Replay the completed TRAIN-only E13 pair without granting domain approval."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ai_fitness_coach.analysis.pose_domain import compare_world_poses
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.quality import JOINT_INDEX


def normalized_positions(world, threshold):
    pose = world.astype(np.float32)
    valid = np.isfinite(pose).all(2) & (pose[:, :, 3] >= threshold)
    xyz = np.zeros(pose.shape[:2] + (3,), dtype=np.float32)
    mask = np.zeros_like(valid)
    for i, frame in enumerate(pose):
        lengths = [np.linalg.norm(frame[s, :3] - frame[h, :3])
                   for s, h in [(11, 23), (12, 24)] if valid[i, s] and valid[i, h]]
        scale = float(np.mean(lengths)) if lengths else 0.
        if valid[i, 23] and valid[i, 24] and np.isfinite(scale) and scale > 1e-6:
            xyz[i, valid[i]] = (frame[valid[i], :3] - (frame[23, :3] + frame[24, :3]) / 2) / scale
            mask[i] = valid[i]
    return xyz, mask


def verify(path):
    summary = json.loads(path.read_text(encoding='utf-8'))
    folder = path.parent
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError('Failed: ' + name)

    source = summary['source']
    check('completed_E13_pair', summary['mode'] == 'paired' and summary['paired_comparison_completed']
          and summary['status'] == 'paired_E13_pilot_complete_not_domain_approval'
          and source['source_id'] == 'rehab26' and source['exercise_id'] == 'E13')
    check('frozen_protocol', sha256(folder / 'protocol.json') == sha256(ROOT / 'configs/pose_domain_pilot.json'))
    check('code_input_provenance', all(sha256(ROOT / p) == h for p, h in summary['provenance_sha256'].items()))
    check('sample_hash', sha256(folder / 'paired_samples.npz') == summary['sample_artifact_sha256'])
    check('reference_hash', sha256(ROOT / source['source_path']) == summary['reference_sha256'] == source['source_sha256'])
    check('RGB_hash', sha256(ROOT / source['rgb_path']) == summary['source_rgb_sha256'])
    check('model_hash', sha256(ROOT / 'models/pose_landmarker_full.task') == summary['current_extractor']['model_sha256'])
    receipt_pointer = json.loads((ROOT / 'results/rehab26_rgb_import/latest.json').read_text())
    receipt_path = ROOT / receipt_pointer['receipt_path']
    receipt = json.loads(receipt_path.read_text())
    entry = next(r for r in receipt['files'] if r['path'] == source['rgb_path'])
    check('official_import_receipt', entry['sha256'] == summary['source_rgb_sha256'] and receipt['archive_md5_verified']
          and receipt['official_archive_md5'] == 'f21dc596f4ef84e21060a43a65c2f30b'
          and (ROOT / receipt['archive_path']).stat().st_size == receipt['archive_bytes'])
    with (ROOT / 'results/g6_group_review/source_local_proposals.csv').open(encoding='utf-8', newline='') as stream:
        roles = {r['local_path']: r for r in csv.DictReader(stream)}
    check('original_TRAIN_world_only', source['partition'] == 'train'
          and roles[source['source_path']]['proposed_partition'] == 'train' and source['source_path'].endswith('_3d.npy'))
    with np.load(folder / 'paired_samples.npz', allow_pickle=False) as data:
        reference = data['reference_world']
        prefix = data['current_prefix_world']
        ids = data['sample_frame_indices']
        times = data['prefix_timestamps_s']
        check('image_shape_separate', data['current_prefix_image'].shape == (112, 33, 4))
    check('native_frame_ids', np.array_equal(ids, np.arange(33, 112)))
    check('sequential_prefix', prefix.shape == (112, 33, 4) and summary['decoded_prefix_frames'] == 112
          and np.array_equal(times, np.arange(112) / 30))
    legacy = np.load(ROOT / source['source_path'], mmap_mode='r', allow_pickle=False)
    check('original_world_reference', reference.shape == (79, 33, 4) and np.array_equal(reference, legacy[ids]))
    current = prefix[ids]
    profile = next(p for p in json.loads((ROOT / 'configs/exercises.json').read_text(encoding='utf-8'))['exercises'] if p['id'] == 'E13')
    replay = compare_world_poses(reference, current, ids, ids, reference_space='world_xyz', current_space='world_xyz', profile=profile)
    check('all_metrics_replayed', replay == summary['comparison'])
    a, am = normalized_positions(reference, .7)
    b, bm = normalized_positions(current, .7)
    errors = np.linalg.norm(a - b, axis=2)[am & bm].astype(float)
    expected = replay['normalized_joint_error_torso_units']
    values = [errors.mean(), np.median(errors), np.quantile(errors, .95), errors.max()]
    check('independent_normalized_errors', len(errors) == expected['count']
          and np.allclose(values, [expected[k] for k in ['mean', 'median', 'p95', 'maximum']], rtol=1e-5, atol=1e-7))
    av = np.isfinite(reference).all(2) & (reference[:, :, 3] >= .7)
    bv = np.isfinite(current).all(2) & (current[:, :, 3] >= .7)
    check('independent_visibility', int((av & bv).sum()) == replay['common_visible']
          and float((av == bv).mean()) == replay['visibility_mask_agreement'])
    for name, names in profile['measurement_joint_sets'].items():
        joints = [JOINT_INDEX[n] for n in names]
        counts = replay['required_chain_counts'][name]
        check('independent_chain_' + name, [int(m[:, joints].all(1).sum()) for m in [av, bv, av & bv]]
              == [counts[k] for k in ['reference_frames', 'current_frames', 'common_frames']])
    check('no_approval_or_evaluation', not summary['domain_equivalence_verified'] and not summary['runtime_activation_allowed']
          and not replay['domain_equivalence_verified'] and not replay['runtime_activation_allowed']
          and summary['new_model_fits'] == summary['validation_arrays_opened'] == summary['test_arrays_opened'] == 0
          and summary['new_camera_data'] is False)
    check('registry_unchanged', sha256(ROOT / 'results/source_model_registry.json') == summary['source_registry_sha256'])
    result = dict(passed=all(checks.values()), checks=checks, summary_sha256=sha256(path),
                  verifier_sha256=sha256(Path(__file__)), import_receipt_sha256=sha256(receipt_path),
                  domain_equivalence_verified=False, runtime_activation_allowed=False)
    (folder / 'paired_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(passed=result['passed'], checks=len(checks), domain_equivalence_verified=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('summary', type=Path)
    verify(parser.parse_args().summary)
