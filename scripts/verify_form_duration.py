"""Independent role/scaler/checkpoint/prediction replay of the duration trial."""
import csv
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
import torch
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.form_duration import assert_fold, rebuild_windows, compare_duration_oof
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.inference.duration_form import DurationFormCheckpoint
from train_form_duration import predict, metrics


def verify():
    torch.set_num_threads(2)
    pointer = json.loads((ROOT / 'results/form_duration_trial/latest.json').read_text())
    path = ROOT / pointer['summary_path']; folder = path.parent
    summary = json.loads(path.read_text()); config = json.loads(folder.joinpath('protocol.json').read_text())
    if any(sha256(ROOT / p) != h for p, h in summary['provenance_sha256'].items()): raise ValueError('Experiment code/protocol changed')
    if any(sha256(ROOT / p) != h for p, h in summary['protected_sha256'].items()): raise ValueError('Recognizer or registry changed')
    parent_path = ROOT / summary['parent_index_path']
    if sha256(parent_path) != summary['parent_index_sha256']: raise ValueError('Parent index changed')
    parent = json.loads(parent_path.read_text()); snapshot = json.loads(folder.joinpath('train_index.json').read_text())
    original = {b['bag_id']: b for b in parent['bags'] if b['partition'] == 'train'}
    records = snapshot['recordings']; by_path = {r['feature_path']: r for r in records}
    raw = {}
    for r in records:
        if r['partition'] != 'train': raise ValueError('External data entered fold snapshot')
        if sha256(ROOT / r['feature_path']) != r['feature_sha256']: raise ValueError('TRAIN features changed')
        raw[r['feature_path']] = np.load(ROOT / r['feature_path'], mmap_mode='r', allow_pickle=False)
    for variant, rows in snapshot['variants'].items():
        if {b['bag_id'] for b in rows} != original.keys(): raise ValueError('Reference denominator changed')
        for b in rows:
            src = original[b['bag_id']]
            if any(b[k] != src[k] for k in ['partition', 'subject_id', 'capture_group_id', 'exercise_id', 'form_target', 'annotation_unit']):
                raise ValueError('Source unit or target changed')
            expected = rebuild_windows(src, by_path[b['feature_path']], raw[b['feature_path']], dict(config, **config['variants'][variant]))
            if b['windows'] != expected: raise ValueError('Window/source support does not replay')
    predictions = {v: [] for v in config['variants']}
    folds = json.loads(folder.joinpath('folds.json').read_text())
    for number, f in enumerate(folds):
        checkpoint = ROOT / f['checkpoint']
        if sha256(checkpoint) != f['checkpoint_sha256']: raise ValueError('Fold checkpoint changed')
        model = DurationFormCheckpoint(checkpoint, allow_research=True)
        if model.metadata['heldout_subjects'] != f['heldout_subjects']: raise ValueError('Fold metadata mismatch')
        rows = [b for b in snapshot['variants'][f['variant']] if b['source_id'] == f['source']]
        fit = [b for b in rows if b['subject_id'] not in f['heldout_subjects']]
        held = [b for b in rows if b['subject_id'] in f['heldout_subjects']]; assert_fold(fit, held)
        fitted = [r for r in records if r['source_id'] == f['source'] and r['subject_id'] not in f['heldout_subjects']]
        if model.metadata['scaler_fit_recordings'] != [r['feature_path'] for r in fitted]: raise ValueError('Scaler fit people mismatch')
        scaler = MaskedStandardizer(clip=config['maximum_standardized_value'])
        for r in fitted: scaler.fit_recording(raw[r['feature_path']], partition='train')
        scaler.freeze()
        if not (np.array_equal(scaler.count, model.scaler.count) and np.allclose(scaler.mean, model.scaler.mean, atol=1e-12)
                and np.allclose(scaler.std, model.scaler.std, atol=1e-12)): raise ValueError('Fold scaler does not refit')
        arrays = {r['feature_path']: scaler.transform(raw[r['feature_path']]) for r in records if r['source_id'] == f['source']}
        pred = predict(model.model, held, arrays, config)
        if metrics(pred) != f['metrics']: raise ValueError('Fold predictions do not reproduce metrics')
        predictions[f['variant']].extend(pred)
        print('VERIFIED FOLD', number + 1, '/', len(folds), flush=True)
    if compare_duration_oof(predictions['form_40'], predictions['form_20'], config['candidate_gate']) != summary['selection']:
        raise ValueError('TRAIN-only candidate decision changed')
    if json.loads(folder.joinpath('selection_before_validation.json').read_text()) != summary['selection']:
        raise ValueError('Selection snapshot mismatch')
    selected = summary['selection']['selected_variant']
    model = DurationFormCheckpoint(ROOT / summary['final_checkpoint'], allow_research=True)
    final_scaler = MaskedStandardizer(clip=config['maximum_standardized_value'])
    for r in records: final_scaler.fit_recording(raw[r['feature_path']], partition='train')
    final_scaler.freeze()
    if not (np.array_equal(final_scaler.count, model.scaler.count) and np.allclose(final_scaler.mean, model.scaler.mean)
            and np.allclose(final_scaler.std, model.scaler.std)): raise ValueError('Final scaler mismatch')
    val_arrays = {}; val_rows = []
    for r in parent['recordings']:
        if r['partition'] != 'validation': continue
        if sha256(ROOT / r['feature_path']) != r['feature_sha256']: raise ValueError('Validation features changed')
        x = np.load(ROOT / r['feature_path'], mmap_mode='r', allow_pickle=False)
        for b in parent['bags']:
            if b['partition'] == 'validation' and b['feature_path'] == r['feature_path']:
                val_rows.append(dict(b, windows=rebuild_windows(b, r, x, dict(config, **config['variants'][selected]))))
        val_arrays[r['feature_path']] = model.scaler.transform(x)
    replay = predict(model.model, val_rows, val_arrays, config)
    if metrics(replay) != summary['conditional_validation']: raise ValueError('Final validation mismatch')
    result = dict(passed=True, fold_checkpoints_replayed=len(folds), fold_scalers_refitted=len(folds),
                  reference_units_and_labels_preserved=True, window_support_replayed=True,
                  selection_TRAIN_only_reproduced=True, final_scaler_TRAIN_refit_reproduced=True,
                  final_validation_reproduced=True, protected_recognizer_unchanged=True,
                  test_arrays_opened=0, runtime_activation_allowed=False,
                  summary_sha256=sha256(path), verifier_sha256=sha256(Path(__file__)))
    folder.joinpath('verification.json').write_text(json.dumps(result, indent=2))
    print('VERIFIED', json.dumps(result), flush=True)


if __name__ == '__main__': verify()
