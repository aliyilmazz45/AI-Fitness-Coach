"""Frozen current13 TRAIN/validation replay, no new fitting or test access."""
import csv
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.current13 import validate_current13
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.quality import JOINT_INDEX
from ai_fitness_coach.inference.current13 import Current13Checkpoint
from train_temporal_bags import Bags, collate
from train_temporal import classification_metrics


def cell_metrics(rows):
    truth = [r['truth_form'] for r in rows]
    prediction = [r['predicted_form'] for r in rows]
    return dict(references=len(rows), unknown=sum(p == 2 for p in prediction),
                false_correct=sum(t == 1 and p == 0 for t, p in zip(truth, prediction)),
                false_incorrect=sum(t == 0 and p == 1 for t, p in zip(truth, prediction)),
                predicted_correct=sum(p == 0 for p in prediction),
                true_correct=sum(t == 0 for t in truth), true_incorrect=sum(t == 1 for t in truth),
                form=classification_metrics(truth, prediction, [0, 1]))


def run():
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    pointer = json.loads((ROOT / 'results/current13_training/latest.json').read_text())
    summary_path = ROOT / pointer['summary_path']
    parent = json.loads(summary_path.read_text())
    index_path = summary_path.with_name('index.json')
    index = json.loads(index_path.read_text()); validate_current13(index)
    if sha256(index_path) != parent['index_sha256']: raise ValueError('Changed source index')
    raw = {}
    for row in index['recordings']:
        if row['partition'] not in {'train', 'validation'}: raise ValueError('Closed test cannot be replayed')
        p = ROOT / row['feature_path']
        if sha256(p) != row['feature_sha256']: raise ValueError('Changed features')
        raw[row['feature_path']] = np.load(p, mmap_mode='r', allow_pickle=False)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    out = ROOT / 'results/current13_form_diagnostics' / run_id; out.mkdir(parents=True)
    rows = []
    for architecture, result in parent['architectures'].items():
        model = Current13Checkpoint(ROOT / result['checkpoint'], allow_conditional_research=True)
        arrays = {p: model.scaler.transform(x) for p, x in raw.items()}
        for partition in ['train', 'validation']:
            refs = [b for b in index['bags'] if b['partition'] == partition]
            loader = DataLoader(Bags(refs, arrays, index['settings']), batch_size=32, collate_fn=collate)
            predictions = {}
            with torch.inference_mode():
                for x, owners, y, f, ids in loader:
                    logits, forms = model.model.forward_bags(x, owners, len(y), y, chunk_size=128)
                    probs = forms.softmax(1).numpy()
                    for i, key in enumerate(ids):
                        predictions[key] = (int(logits[i].argmax()), int(forms[i].argmax()), float(probs[i, 1]))
            for b in refs:
                recognition, form, probability = predictions.get(b['bag_id'], (13, 2, None))
                rows.append(dict(architecture=architecture, partition=partition, bag_id=b['bag_id'],
                                 source_id=b['source_id'], exercise_id=b['exercise_id'], subject_id=b['subject_id'],
                                 source_path=b['source_path'], annotation_unit=b['annotation_unit'],
                                 truth_form=b['form_target'], predicted_form=form, probability_incorrect=probability,
                                 recognition_correct=recognition == b['class_index'], windows=len(b['windows'])))
            print('REPLAY', architecture, partition, len(refs), flush=True)
    cells = []
    for architecture in parent['architectures']:
        for partition in ['train', 'validation']:
            subset = [r for r in rows if r['architecture'] == architecture and r['partition'] == partition]
            cells.append(dict(architecture=architecture, partition=partition, group='all', **cell_metrics(subset)))
            for source in ['seven', 'rehab24', 'rehab26']:
                source_rows = [r for r in subset if r['source_id'] == source]
                cells.append(dict(architecture=architecture, partition=partition, group=source, **cell_metrics(source_rows)))
                for exercise in sorted({r['exercise_id'] for r in source_rows}):
                    group = [r for r in source_rows if r['exercise_id'] == exercise]
                    cells.append(dict(architecture=architecture, partition=partition, group=source + ':' + exercise, **cell_metrics(group)))
    # Anchor the diagnostic replay to the already reported validation, not new selection.
    for architecture, result in parent['architectures'].items():
        actual = next(c for c in cells if c['architecture'] == architecture and c['partition'] == 'validation' and c['group'] == 'all')['form']
        if actual != result['validation']['manual_form']: raise ValueError('Frozen validation did not replay exactly')
    with (out / 'predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = dict(run_id=run_id, status='frozen_model_form_diagnostics_complete',
                   parent_summary_path=pointer['summary_path'], parent_summary_sha256=sha256(summary_path),
                   index_path=index_path.relative_to(ROOT).as_posix(), index_sha256=sha256(index_path),
                   cells=cells, new_model_fits=0, test_coordinate_arrays_opened=0,
                   validation_replay_matches_report=True, runtime_activation_allowed=False,
                   provenance_sha256={p: sha256(ROOT / p) for p in ['scripts/diagnose_current13_form.py',
                        'src/ai_fitness_coach/inference/current13.py', 'scripts/train_temporal_bags.py']})
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out.parent / 'latest.json').write_text(json.dumps(dict(run_id=run_id, summary_path=(out / 'summary.json').relative_to(ROOT).as_posix()), indent=2))
    print('COMPLETE', run_id, flush=True)


if __name__ == '__main__': run()
