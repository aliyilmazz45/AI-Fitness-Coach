"""TRAIN-group duration ablation, then one selected all13 form-only fit/replay."""
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.current13 import validate_current13
from ai_fitness_coach.data.form_duration import rebuild_windows, grouped_folds, assert_fold, compare_duration_oof
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.data.pose_cache import sha256, cache_lock
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.training.form_only import FormOnlyBagCNN
from ai_fitness_coach.inference.duration_form import DurationFormCheckpoint
from train_temporal_bags import Bags, collate
from train_temporal import classification_metrics


def metrics(rows):
    y = [r['truth'] for r in rows]; p = [r['prediction'] for r in rows]
    return dict(references=len(rows), unknown=sum(v == 2 for v in p),
                false_correct=sum(a == 1 and b == 0 for a, b in zip(y, p)),
                form=classification_metrics(y, p, [0, 1]))


def predict(model, rows, arrays, config):
    loader = DataLoader(Bags(rows, arrays, config), batch_size=config['batch_size'], collate_fn=collate)
    output = {}; model.eval()
    with torch.inference_mode():
        for x, owners, exercise, form, ids in loader:
            logits = model.forward_bags(x, owners, exercise); probs = logits.softmax(1)
            for i, key in enumerate(ids): output[key] = (int(logits[i].argmax()), float(probs[i, 1]))
    return [dict(bag_id=b['bag_id'], source_id=b['source_id'], exercise_id=b['exercise_id'],
                 subject_id=b['subject_id'], truth=b['form_target'], prediction=output.get(b['bag_id'], (2, None))[0],
                 probability_incorrect=output.get(b['bag_id'], (2, None))[1]) for b in rows]


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def fit_model(rows, records, raw, config, variant, checkpoint, scope, heldout, provenance, index_hash):
    if any(r['partition'] != 'train' for r in rows + records): raise ValueError('Fit/scaler is TRAIN only')
    if set(heldout) & {r['subject_id'] for r in rows + records}: raise ValueError('Heldout person entered fitting')
    seed = config['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    scaler = MaskedStandardizer(clip=config['maximum_standardized_value'])
    for r in records: scaler.fit_recording(raw[r['feature_path']], partition='train')
    scaler.freeze()
    arrays = {p: scaler.transform(x) for p, x in raw.items()}
    dataset = Bags(rows, arrays, config, training=True)
    if not len(dataset): raise ValueError('Empty training bags')
    counts = Counter((r['class_index'], r['form_target']) for r in dataset.rows)
    classes = sorted({r['class_index'] for r in rows})
    if any(not counts[(c, f)] for c in classes for f in [0, 1]): raise ValueError('TRAIN exercise/form cell missing')
    weights = torch.zeros(26, dtype=torch.float32)
    for (c, f), count in counts.items(): weights[c * 2 + f] = len(dataset) / (len(classes) * 2 * count)
    mc = dict(feature_dim=314, projection_dim=config['projection_dim'], hidden_dim=config['hidden_dim'], dropout=config['dropout'])
    model = FormOnlyBagCNN(**mc)
    initial_hash = hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    history = []
    for epoch in range(config['epochs']):
        dataset.epoch = epoch; model.train(); losses = []
        for x, owners, exercise, forms, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_bags(x, owners, exercise)
            loss = (torch.nn.functional.cross_entropy(logits, forms, reduction='none') * weights[exercise * 2 + forms]).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch + 1, train_loss=float(np.mean(losses))))
    metadata = dict(schema='duration_form_checkpoint_v1', training_scope=scope, model_config=mc, scaler=scaler.to_dict(),
        class_schema_version=3, trained_exercise_ids=[CATALOG_IDS[c] for c in classes],
        window_frames=config['variants'][variant]['window_frames'], variant=variant, feature_dim=314,
        feature_schema='world_torso_v1', source_domain='current_rgb_full_world',
        output_unit='source_annotation_bag_manual_exercise', fit_subjects=sorted({r['subject_id'] for r in records}),
        heldout_subjects=heldout, scaler_fit_recordings=[r['feature_path'] for r in records],
        runtime_activation_allowed=False, final_test_evaluated=False, recognizer_weights_changed=False,
        epoch=config['epochs'], seed=seed, checkpoint_rule='fixed_final_epoch',
        provenance_sha256=provenance, parent_index_sha256=index_hash)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(metadata=metadata, state_dict=model.state_dict()), checkpoint)
    checkpoint.with_suffix('.metadata.json').write_text(json.dumps(dict(metadata, checkpoint_sha256=sha256(checkpoint)), indent=2))
    restored = DurationFormCheckpoint(checkpoint, allow_research=True)
    if not all(torch.equal(v, restored.model.state_dict()[k]) for k, v in model.state_dict().items()): raise ValueError('Reload mismatch')
    return restored, arrays, history, initial_hash


def run():
    config_path = ROOT / 'configs/form_duration_trial.json'; config = json.loads(config_path.read_text())
    torch.set_num_threads(config['cpu_threads']); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    index_path = ROOT / config['parent_index']; index = json.loads(index_path.read_text()); validate_current13(index)
    parent = json.loads((ROOT / config['parent_summary']).read_text())
    protected = {r['checkpoint']: sha256(ROOT / r['checkpoint']) for r in parent['architectures'].values()}
    protected['results/source_model_registry.json'] = sha256(ROOT / 'results/source_model_registry.json')
    records = [r for r in index['recordings'] if r['partition'] == 'train']
    rows = [b for b in index['bags'] if b['partition'] == 'train']; by_path = {r['feature_path']: r for r in records}
    raw = {}
    for r in records:
        p = ROOT / r['feature_path']
        if sha256(p) != r['feature_sha256']: raise ValueError('Changed TRAIN features')
        raw[r['feature_path']] = np.load(p, mmap_mode='r', allow_pickle=False)
    sources = ['seven', 'rehab24', 'rehab26']; variants = {}; plans = {}
    for variant, window_settings in config['variants'].items():
        settings = dict(config, **window_settings)
        variants[variant] = [dict(b, windows=rebuild_windows(b, by_path[b['feature_path']], raw[b['feature_path']], settings)) for b in rows]
    numeric_drift = Counter(b['source_id'] for a, b in zip(rows, variants['form_40']) if a['windows'] != b['windows'])
    for source in sources:
        subset = [b for b in variants['form_40'] if b['source_id'] == source]
        folds, method = grouped_folds(subset, config['seed'], config['folds_per_source'])
        for group in folds:
            for variant in variants:
                source_rows = [b for b in variants[variant] if b['source_id'] == source]
                assert_fold([b for b in source_rows if b['subject_id'] not in group], [b for b in source_rows if b['subject_id'] in group])
        plans[source] = dict(method=method, heldout_groups=folds)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    out = ROOT / 'results/form_duration_trial' / run_id; out.mkdir(parents=True)
    model_dir = ROOT / 'models/form_duration_trial' / run_id
    (out / 'protocol.json').write_bytes(config_path.read_bytes())
    (out / 'train_index.json').write_text(json.dumps(dict(recordings=records, variants=variants), indent=2))
    (out / 'fold_plan.json').write_text(json.dumps(plans, indent=2))
    paths = ['configs/form_duration_trial.json', 'scripts/train_form_duration.py', 'src/ai_fitness_coach/data/form_duration.py',
             'src/ai_fitness_coach/training/form_only.py', 'src/ai_fitness_coach/inference/duration_form.py',
             'src/ai_fitness_coach/features/scaling.py', 'scripts/train_temporal_bags.py', 'scripts/train_temporal.py']
    provenance = {p: sha256(ROOT / p) for p in paths}
    fold_results = []; predictions = {v: [] for v in variants}; start = perf_counter()
    with cache_lock(out.parent):
        for source_index, source in enumerate(sources):
            for number, heldout in enumerate(plans[source]['heldout_groups']):
                initial = []
                for variant in variants:
                    source_rows = [b for b in variants[variant] if b['source_id'] == source]
                    fit = [b for b in source_rows if b['subject_id'] not in heldout]; held = [b for b in source_rows if b['subject_id'] in heldout]
                    fit_records = [r for r in records if r['source_id'] == source and r['subject_id'] not in heldout]
                    source_raw = {r['feature_path']: raw[r['feature_path']] for r in records if r['source_id'] == source}
                    cfg = dict(config, seed=config['seed'] + source_index * 100 + number)
                    checkpoint = model_dir / variant / (source + '_' + str(number)) / 'final.pt'
                    model, arrays, history, init_hash = fit_model(fit, fit_records, source_raw, cfg, variant, checkpoint,
                        'within_source_TRAIN_fold', heldout, provenance, sha256(index_path))
                    initial.append(init_hash)
                    pred = predict(model.model, held, arrays, config)
                    predictions[variant].extend(pred)
                    result = dict(source=source, fold=number, variant=variant, heldout_subjects=heldout,
                                  checkpoint=checkpoint.relative_to(ROOT).as_posix(), checkpoint_sha256=sha256(checkpoint),
                                  metrics=metrics(pred), history=history, initial_weights_sha256=init_hash)
                    fold_results.append(result)
                    (out / 'folds.json').write_text(json.dumps(fold_results, indent=2))
                    print('FOLD', source, number, variant, json.dumps(result['metrics']), flush=True)
                if len(set(initial)) != 1: raise ValueError('Paired variants did not start with identical weights')
        for variant in predictions:
            if len(predictions[variant]) != len(rows) or len({p['bag_id'] for p in predictions[variant]}) != len(rows):
                raise ValueError('OOF references missing or duplicated')
        selection = compare_duration_oof(predictions['form_40'], predictions['form_20'], config['candidate_gate'])
        (out / 'selection_before_validation.json').write_text(json.dumps(selection, indent=2))
        save_csv(out / 'oof_predictions.csv', [dict(variant=v, **r) for v, pred in predictions.items() for r in pred])
        variant = selection['selected_variant']
        checkpoint = model_dir / variant / 'all_sources' / 'final.pt'
        model, arrays, history, _ = fit_model(variants[variant], records, raw, config, variant, checkpoint,
            'all_source_TRAIN_final', [], provenance, sha256(index_path))
        # The only new external validation comparison is after the TRAIN-only decision is frozen.
        val_rows = []; val_raw = {}
        for r in index['recordings']:
            if r['partition'] != 'validation': continue
            p = ROOT / r['feature_path']
            if sha256(p) != r['feature_sha256']: raise ValueError('Changed validation features')
            val_raw[r['feature_path']] = np.load(p, mmap_mode='r', allow_pickle=False)
        val_records = {r['feature_path']: r for r in index['recordings'] if r['partition'] == 'validation'}
        for b in index['bags']:
            if b['partition'] == 'validation':
                settings = dict(config, **config['variants'][variant])
                val_rows.append(dict(b, windows=rebuild_windows(b, val_records[b['feature_path']], val_raw[b['feature_path']], settings)))
        val_arrays = {p: model.scaler.transform(x) for p, x in val_raw.items()}
        val_pred = predict(model.model, val_rows, val_arrays, config)
        save_csv(out / 'validation_predictions.csv', val_pred)
        report = dict(run_id=run_id, status='completed_duration_ablation_and_conditional_form_candidate',
            selection=selection, internal_OOF={v: metrics(pred) for v, pred in predictions.items()},
            per_source_OOF={v: {s: metrics([p for p in pred if p['source_id'] == s]) for s in sources} for v, pred in predictions.items()},
            fold_plan=plans, internal_fit_count=len(fold_results), final_fit_count=1,
            original_empty_TRAIN=sum(not b['windows'] for b in rows),
            exact_fraction_control_window_changes_by_source=dict(numeric_drift),
            empty_TRAIN_by_variant={v: sum(not b['windows'] for b in bags) for v, bags in variants.items()},
            final_checkpoint=checkpoint.relative_to(ROOT).as_posix(), final_checkpoint_sha256=sha256(checkpoint),
            final_TRAIN_history=history, conditional_validation=metrics(val_pred),
            per_source_validation={s: metrics([r for r in val_pred if r['source_id'] == s]) for s in sources},
            per_exercise_validation={e: metrics([r for r in val_pred if r['exercise_id'] == e]) for e in CATALOG_IDS},
            original_joint_CNN_validation=parent['architectures']['cnn']['validation']['manual_form'],
            selected_before_external_validation=True, external_validation_evaluated_once=True,
            global_person_independence_verified=False, runtime_activation_allowed=False,
            test_arrays_opened=0, recognizer_weights_changed=False, protected_sha256=protected,
            parent_index_path=config['parent_index'], parent_index_sha256=sha256(index_path),
            provenance_sha256=provenance, elapsed_s=perf_counter() - start)
        if any(sha256(ROOT / p) != h for p, h in protected.items()): raise ValueError('Protected recognizer changed')
        (out / 'summary.json').write_text(json.dumps(report, indent=2))
        (out.parent / 'latest.json').write_text(json.dumps(dict(run_id=run_id, summary_path=(out / 'summary.json').relative_to(ROOT).as_posix()), indent=2))
    print('COMPLETE', run_id, json.dumps(selection), json.dumps(report['conditional_validation']), flush=True)


if __name__ == '__main__': run()
