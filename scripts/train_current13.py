"""Two-architecture conditional 13-exercise RGB recognition/form comparison."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.current13 import validate_current13
from ai_fitness_coach.data.pose_cache import sha256, cache_lock
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.training.bags import TemporalBagNet, supervised_bag_loss
from ai_fitness_coach.inference.current13 import Current13Checkpoint
from train_temporal_bags import Bags, collate, evaluate


def train():
    pointer = json.loads((ROOT / 'results/current13_preparation/latest.json').read_text())
    index_path = ROOT / pointer['index_path']
    index = json.loads(index_path.read_text())
    validate_current13(index)
    config = index['settings']
    for path, digest in index['provenance_sha256'].items():
        if sha256(ROOT / path) != digest:
            raise ValueError('Preparation provenance changed: ' + path)
    torch.set_num_threads(config['cpu_threads'])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    scaler = MaskedStandardizer(clip=config['max_standardized_value'])
    raw = {}
    for row in index['recordings']:
        path = ROOT / row['feature_path']
        if sha256(path) != row['feature_sha256']:
            raise ValueError('Source feature hash mismatch')
        x = np.load(path, mmap_mode='r', allow_pickle=False)
        if x.shape != (row['frames'], 314) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError('Source feature shape/dtype/finite check failed')
        raw[row['feature_path']] = x
        if row['partition'] == 'train':
            scaler.fit_recording(x, partition='train')
    scaler.freeze()
    arrays = {p: scaler.transform(x) for p, x in raw.items()}
    partitions = {p: [b for b in index['bags'] if b['partition'] == p] for p in ['train', 'validation']}
    usable = [b for b in partitions['train'] if b['windows']]

    def weights(values, classes):
        counts = Counter(values)
        return torch.tensor([len(values) / (classes * counts[i]) if counts[i] else 0. for i in range(classes)], dtype=torch.float32)

    class_weights = weights([b['class_index'] for b in usable], 13)
    form_weights = weights([b['form_target'] for b in usable], 2)
    provenance_files = ['scripts/train_current13.py', 'scripts/train_temporal_bags.py',
        'src/ai_fitness_coach/data/current13.py', 'src/ai_fitness_coach/inference/current13.py',
        'src/ai_fitness_coach/features/scaling.py', 'src/ai_fitness_coach/training/bags.py',
        'src/ai_fitness_coach/training/models.py']
    provenance = {p: sha256(ROOT / p) for p in provenance_files}
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    out = ROOT / 'results/current13_training' / run_id
    out.mkdir(parents=True)
    (out / 'index.json').write_bytes(index_path.read_bytes())
    (out / 'protocol.json').write_text(json.dumps(config, indent=2))
    results = {}
    registry_hash = sha256(ROOT / 'results/source_model_registry.json')
    with cache_lock(ROOT / 'results/current13_training'):
        for architecture in config['architectures']:
            random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
            model_config = dict(architecture=architecture, feature_dim=314, num_classes=13,
                                projection_dim=config['projection_dim'], hidden_dim=config['hidden_dim'], dropout=config['dropout'])
            model = TemporalBagNet(**model_config)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
            dataset = Bags(partitions['train'], arrays, config, training=True)
            loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate,
                                generator=torch.Generator().manual_seed(config['seed']), num_workers=0)
            validation_loader = DataLoader(Bags(partitions['validation'], arrays, config), batch_size=config['batch_size'], collate_fn=collate)
            directory = ROOT / 'models/current13' / run_id / architecture
            directory.mkdir(parents=True)
            checkpoint = directory / 'best.pt'
            best = -float('inf'); stale = 0; history = []; started = perf_counter()
            for epoch in range(1, config['max_epochs'] + 1):
                if (ROOT / 'results/current13_pipeline/STOP').exists():
                    raise RuntimeError('Pipeline STOP requested; saved checkpoints retained')
                dataset.epoch = epoch; model.train(); losses = []
                for x, owners, y, f, _ in loader:
                    optimizer.zero_grad(set_to_none=True)
                    logits, forms = model.forward_bags(x, owners, len(y), y)
                    loss = supervised_bag_loss(logits, forms, y, f, form_weight=config['form_loss_weight'],
                                               class_weights=class_weights, form_weights=form_weights)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step(); losses.append(float(loss.detach()))
                metrics = evaluate(model, validation_loader, partitions['validation'], list(range(13)), 128)
                score = metrics['recognition']['macro_f1'] + .3 * metrics['manual_form']['macro_f1']
                history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation=metrics, selection_score=score))
                if score > best + config['minimum_selection_improvement']:
                    best = score; stale = 0
                    metadata = dict(schema='current13_conditional_checkpoint_v1', catalog_ids=list(CATALOG_IDS),
                        trained_exercise_ids=list(CATALOG_IDS), form_trained_exercise_ids=list(CATALOG_IDS),
                        source_domain='current_rgb_full_world', feature_schema='world_torso_v1', feature_dim=314,
                        feature_config=index['feature_config'], window_frames=40, output_unit='source_annotation_bag',
                        model_config=model_config, scaler=scaler.to_dict(), class_schema_version=3,
                        runtime_activation_allowed=False, global_person_independence_verified=False,
                        final_test_evaluated=False, rehab24_exact_boundaries_verified=False,
                        validation_scope='conditional_source_local_roles_mixed_annotation_units',
                        validation=metrics, run_id=run_id, epoch=epoch, seed=config['seed'],
                        index_sha256=sha256(index_path), provenance_sha256=provenance)
                    temporary = checkpoint.with_suffix('.partial')
                    torch.save(dict(metadata=metadata, state_dict=model.state_dict()), temporary)
                    temporary.replace(checkpoint)
                    checkpoint.with_suffix('.metadata.json').write_text(json.dumps(dict(metadata, checkpoint_sha256=sha256(checkpoint)), indent=2))
                else:
                    stale += 1
                (out / (architecture + '_history.json')).write_text(json.dumps(history, indent=2))
                print(json.dumps(dict(architecture=architecture, epoch=epoch, recognition_macro_f1=metrics['recognition']['macro_f1'],
                                      manual_form_macro_f1=metrics['manual_form']['macro_f1'], selection_score=score)), flush=True)
                if stale >= config['early_stopping_patience']: break
            restored = Current13Checkpoint(checkpoint, allow_conditional_research=True)
            replay = evaluate(restored.model, validation_loader, partitions['validation'], list(range(13)), 128)
            if replay != restored.metadata['validation']:
                raise ValueError('Reloaded model did not reproduce saved validation metrics')
            by_source = {}
            for source in ['seven', 'rehab24', 'rehab26']:
                refs = [b for b in partitions['validation'] if b['source_id'] == source]
                subset_loader = DataLoader(Bags(refs, arrays, config), batch_size=config['batch_size'], collate_fn=collate)
                supported = sorted({b['class_index'] for b in refs})
                by_source[source] = evaluate(restored.model, subset_loader, refs, supported, 128)
            results[architecture] = dict(checkpoint=checkpoint.relative_to(ROOT).as_posix(), checkpoint_sha256=sha256(checkpoint),
                best_epoch=restored.metadata['epoch'], epochs_run=len(history), selection_score=best, validation=replay,
                validation_by_source=by_source, reload_reproduced=True, elapsed_s=perf_counter() - started)
        selected = max(results, key=lambda a: results[a]['selection_score'])
        if sha256(ROOT / 'results/source_model_registry.json') != registry_hash:
            raise ValueError('Source registry changed during candidate training')
        summary = dict(run_id=run_id, status='conditional_current13_comparison_complete_not_live_acceptance',
                       architectures=results, selected_architecture=selected, selected_checkpoint=results[selected]['checkpoint'],
                       index_sha256=sha256(index_path), provenance_sha256=provenance,
                       trained_exercise_ids=list(CATALOG_IDS), form_trained_exercise_ids=list(CATALOG_IDS),
                       validation_scope='conditional_source_local_roles_mixed_annotation_units',
                       global_person_independence_verified=False, runtime_activation_allowed=False,
                       final_test_evaluated=False, source_registry_sha256=registry_hash,
                       environment=dict(torch=str(torch.__version__), numpy=np.__version__, device='cpu', cpu_threads=config['cpu_threads']))
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        pointer = out.parent / 'latest.partial'
        pointer.write_text(json.dumps(dict(run_id=run_id, summary_path=(out / 'summary.json').relative_to(ROOT).as_posix()), indent=2))
        pointer.replace(out.parent / 'latest.json')
    print('COMPLETE', json.dumps(dict(run_id=run_id, selected_architecture=selected)), flush=True)


if __name__ == '__main__':
    train()
