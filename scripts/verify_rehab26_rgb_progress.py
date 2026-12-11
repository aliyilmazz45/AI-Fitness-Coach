"""Inspect the separate TRAIN queue, hashes, timing audit and completed outputs."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_rehab26_rgb as prep


def verify():
    report = json.loads((prep.REPORT / 'latest.json').read_text())
    folder = prep.REPORT / report['run_id']
    snapshot = (folder / 'summary.json').read_bytes()
    report = json.loads(snapshot)
    plan_path = folder / 'plan.json'
    plan = json.loads(plan_path.read_text())
    audit_path = prep.REPORT / 'alignment_audit.json'
    audit = json.loads(audit_path.read_text())
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError('Failed: ' + name)

    check('frozen_inputs', all(prep.sha256(prep.ROOT / p) == h for p, h in plan['provenance_sha256'].items()))
    check('registry_unchanged', prep.sha256(prep.ROOT / 'results/source_model_registry.json') == plan['source_registry_sha256'])
    queue = prep.train_queue(prep.read_csv(prep.INPUTS[1]), prep.read_csv(prep.INPUTS[2]), prep.read_csv(prep.INPUTS[3]))
    check('exact_TRAIN_queue', {r['local_path'] for r in queue} == {r['local_path'] for r in plan['rows']} and len(queue) == 27)
    rows = {r['local_path']: r for r in plan['rows']}
    for i, row in enumerate(plan['rows']):
        with (prep.ROOT / row['legacy_source_path']).open('rb') as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError('Unsupported NPY header')
        check('legacy_shape_header_' + str(i), shape == (row['legacy_frame_count'], 33, 4))
    check('timing_audit_counts', audit['mismatched_frame_counts'] == 20 and audit['matching_frame_counts'] == 7
          and audit['RGB_header_frames'] == sum(r['frames'] for r in plan['rows']) == 344767
          and audit['legacy_header_frames'] == sum(r['legacy_frame_count'] for r in plan['rows']) == 340750)
    check('no_annotation_transfer', plan['annotation_transfer_allowed'] is False and audit['annotation_transfer_allowed'] is False
          and all(r['RGB_legacy_temporal_alignment_verified'] is False and r['interval_audit']['transfer_to_RGB_allowed'] is False for r in plan['rows']))
    sources = [r['source_path'] for r in report['records']]
    check('unique_completed_sources', len(set(sources)) == len(sources) == report['completed_videos'])
    for i, record in enumerate(report['records']):
        row = rows[record['source_path']]
        pose_path = prep.ROOT / record['pose_cache_path']
        prep.validate_cache(pose_path, pose_path.stem, row, report['extractor'])
        check('completed_pose_hash_' + str(i), prep.sha256(pose_path) == record['pose_cache_sha256'])
        path = prep.ROOT / record['feature_path']
        check('completed_feature_hash_' + str(i), prep.sha256(path) == record['feature_sha256'])
        x = np.load(path, allow_pickle=False)
        check('completed_feature_shape_' + str(i), x.dtype == np.float32 and x.shape == (record['feature_frames'], 314) and np.isfinite(x).all())
        check('completed_native_count_' + str(i), record['native_frames'] == row['frames'] and record['annotation_transfer_allowed'] is False)
    check('no_evaluation_or_activation', report['new_model_fits'] == report['validation_arrays_opened'] == report['test_arrays_opened'] == 0
          and report['domain_equivalence_verified'] is False and report['runtime_activation_allowed'] is False)
    result = dict(passed=True, checks=checks, run_id=report['run_id'], status_at_check=report['status'],
                  completed_videos=report['completed_videos'], candidate_videos=27,
                  all_TRAIN_complete=report['completed_videos'] == 27 and report['status'] == 'complete_TRAIN_preprocessing_not_training_approval',
                  plan_sha256=prep.sha256(plan_path), audit_sha256=prep.sha256(audit_path),
                  summary_sha256=hashlib.sha256(snapshot).hexdigest(), verifier_sha256=prep.sha256(Path(__file__)),
                  scope='Header/provenance and completed output integrity only; no model accuracy or temporal alignment acceptance')
    prep.atomic_json(prep.REPORT / 'verification_latest.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'checks'}))


if __name__ == '__main__':
    verify()
