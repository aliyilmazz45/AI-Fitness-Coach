"""Real-data preflight now; scaler/checkpoint/validation replay after the pipeline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from ai_fitness_coach.data.current13 import rgb_repetition_windows, validate_current13
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.scaling import MaskedStandardizer
from prepare_current13 import source_annotations


def preflight():
    config = json.loads((ROOT / 'configs/current13_pipeline.json').read_text())
    annotations = source_annotations(config)
    resolution = json.loads((ROOT / 'results/rehab26_alignment_resolution/latest.json').read_text())
    if not resolution['native_index_semantics_source_verified'] or not resolution['annotation_transfer_to_verified_RGB_cache_allowed']:
        raise ValueError('Resolve published native frame semantics before supervision')
    current = json.loads((ROOT / 'results/rehab26_current_rgb/latest.json').read_text())
    rows = []
    for record in current['records']:
        path = ROOT / record['feature_path']
        if sha256(path) != record['feature_sha256']:
            raise ValueError('Completed features changed')
        x = np.load(path, mmap_mode='r', allow_pickle=False)
        record_id = Path(record['source_path']).stem.rsplit('_cam', 1)[0]
        refs = [r for r in annotations if r['video_id'] == record_id]
        usable = Counter()
        empty = 0
        for ref in refs:
            windows = rgb_repetition_windows(x, record['native_frames'], int(ref['first_frame']), int(ref['last_frame']), config)
            if windows: usable[ref['correctness_score']] += 1
            else: empty += 1
        rows.append(dict(source_path=record['source_path'], feature_frames=len(x), reference_repetition_views=len(refs),
                         usable_correct=usable['1'], usable_incorrect=usable['5'], empty_references_retained=empty))
    report = dict(status='real_completed_cache_supervision_preflight_not_model_accuracy',
                  completed_TRAIN_sources_checked=len(rows), records=rows, test_arrays_opened=0,
                  runtime_activation_allowed=False, model_training_performed=False,
                  source_semantics_sha256=resolution['local_semantics_sha256'],
                  verifier_sha256=sha256(Path(__file__)))
    out = ROOT / 'results/current13_preparation/real_cache_preflight.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


def verify():
    pointer = json.loads((ROOT / 'results/current13_training/latest.json').read_text())
    summary_path = ROOT / pointer['summary_path']
    folder = summary_path.parent
    summary = json.loads(summary_path.read_text())
    index_path = folder / 'index.json'
    index = json.loads(index_path.read_text())
    validate_current13(index)
    if sha256(index_path) != summary['index_sha256']:
        raise ValueError('Training index changed')
    for p, digest in {**index['provenance_sha256'], **summary['provenance_sha256']}.items():
        if sha256(ROOT / p) != digest: raise ValueError('Changed experiment dependency: ' + p)
    import torch
    from torch.utils.data import DataLoader
    from ai_fitness_coach.inference.current13 import Current13Checkpoint
    from train_temporal_bags import Bags, collate, evaluate
    torch.set_num_threads(index['settings']['cpu_threads'])
    scaler = MaskedStandardizer(clip=index['settings']['max_standardized_value'])
    raw = {}
    for row in index['recordings']:
        path = ROOT / row['feature_path']
        if sha256(path) != row['feature_sha256']: raise ValueError('Feature changed')
        x = np.load(path, mmap_mode='r', allow_pickle=False)
        raw[row['feature_path']] = x
        if row['partition'] == 'train': scaler.fit_recording(x, partition='train')
    scaler.freeze()
    arrays = {p: scaler.transform(x) for p, x in raw.items()}
    refs = [b for b in index['bags'] if b['partition'] == 'validation']
    loader = DataLoader(Bags(refs, arrays, index['settings']), batch_size=index['settings']['batch_size'], collate_fn=collate)
    replayed = {}
    for architecture, result in summary['architectures'].items():
        checkpoint = ROOT / result['checkpoint']
        if sha256(checkpoint) != result['checkpoint_sha256']: raise ValueError('Checkpoint changed')
        restored = Current13Checkpoint(checkpoint, allow_conditional_research=True)
        if (not np.array_equal(scaler.count, restored.scaler.count)
                or not np.allclose(scaler.mean, restored.scaler.mean, atol=1e-10, rtol=1e-10)
                or not np.allclose(scaler.std, restored.scaler.std, atol=1e-10, rtol=1e-10)):
            raise ValueError('Scaler does not reproduce TRAIN-only refit')
        metrics = evaluate(restored.model, loader, refs, list(range(13)), 128)
        if metrics != result['validation'] or metrics != restored.metadata['validation']:
            raise ValueError('Independent checkpoint evaluation mismatch')
        replayed[architecture] = True
    selected = max(summary['architectures'], key=lambda a: summary['architectures'][a]['selection_score'])
    if selected != summary['selected_architecture'] or summary['selected_checkpoint'] != summary['architectures'][selected]['checkpoint']:
        raise ValueError('Validation selection mismatch')
    if sha256(ROOT / 'results/source_model_registry.json') != summary['source_registry_sha256']:
        raise ValueError('Historical source registry changed')
    result = dict(passed=True, checkpoint_replay=replayed, scaler_TRAIN_refit_reproduced=True,
                  source_registry_unchanged=True, global_person_independence_verified=False,
                  final_test_evaluated=False, runtime_activation_allowed=False,
                  summary_sha256=sha256(summary_path), index_sha256=sha256(index_path), verifier_sha256=sha256(Path(__file__)))
    (folder / 'verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    preflight() if args.preflight else verify()
