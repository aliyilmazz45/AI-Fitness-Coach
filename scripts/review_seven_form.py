"""Frozen-encoder video-form diagnosis and a predeclared representation comparison.

Only parent source train/validation features are read. No parent code, weights,
split, labels, feature cache or model registry is changed.
"""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.bag_statistics import latent_statistics, fit_statistics_scaler, probe_inputs
from ai_fitness_coach.training.form_probe import FrozenFormHead
from ai_fitness_coach.inference.form_probe import FrozenFormProbe
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from train_temporal import classification_metrics


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def form_metrics(rows, probabilities):
    truth = [b['form_target'] for b in rows]
    prediction = [int(probabilities[b['bag_id']].argmax()) if b['bag_id'] in probabilities else 2 for b in rows]
    return dict(coverage=sum(b['bag_id'] in probabilities for b in rows)/len(rows),
                **classification_metrics(truth, prediction, [0,1]))


def main():
    config_path = ROOT/'configs/form_probe.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    summary_path = ROOT/config['parent_summary']
    parent = json.loads(summary_path.read_text())
    index_path = ROOT/parent['index_path']
    if sha256(index_path) != parent['index_sha256']:
        raise ValueError('Parent frozen index changed')
    index = json.loads(index_path.read_text()); validate_bag_index(index)
    if index['protocol'] != 'seven_bag_pilot':
        raise ValueError('Only complete Seven video-level source pilot is permitted')
    for p,digest in {**index['provenance_sha256'], **parent['provenance_sha256']}.items():
        if sha256(ROOT/p) != digest: raise ValueError('Parent dependency changed: '+p)
    torch.set_num_threads(config['cpu_threads']); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    chosen = parent['results'][config['parent_architecture']]
    checkpoint_path = ROOT/chosen['checkpoint']
    if sha256(checkpoint_path) != chosen['checkpoint_sha256']:
        raise ValueError('Parent checkpoint changed')
    frozen = TemporalBagCheckpoint(checkpoint_path, allow_incomplete_research=True)
    frozen.model.requires_grad_(False); frozen.model.eval()
    initial_digest = state_digest(frozen.model)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out = ROOT/'results/form_probe'/run_id; out.mkdir(parents=True)
    # Freeze the protocol and complete input index before any new evaluation.
    (out/'protocol.json').write_text(json.dumps(config, indent=2))
    (out/'index.json').write_bytes(index_path.read_bytes())
    paths = ['scripts/review_seven_form.py','configs/form_probe.json',
             'src/ai_fitness_coach/features/bag_statistics.py',
             'src/ai_fitness_coach/training/form_probe.py','src/ai_fitness_coach/inference/form_probe.py']
    provenance = {p:sha256(ROOT/p) for p in paths}
    feature_hashes = {}; statistics = {}; parent_prob = {}; parent_class = {}; quality = {}
    by_path = {}
    for b in index['bags']: by_path.setdefault(b['feature_path'], []).append(b)
    started = time.perf_counter()
    for n,r in enumerate(index['recordings'], 1):
        if r['partition'] not in {'train','validation'}: raise ValueError('Test coordinate access forbidden')
        path = ROOT/r['feature_path']
        if sha256(path) != r['feature_sha256']: raise ValueError('Feature changed')
        feature_hashes[r['feature_path']] = r['feature_sha256']
        raw = np.load(path, mmap_mode='r', allow_pickle=False)
        if raw.shape != (r['frames'],314) or raw.dtype != np.float32: raise ValueError('Invalid parent feature array')
        for bag in by_path[r['feature_path']]:
            key = bag['bag_id']; quality[key] = dict(normalized_fraction=float(raw[:,313].mean()),
                mean_joint_fraction=float(raw[:,132:165].mean()), windows=len(bag['windows']))
            if not bag['windows']: continue
            encoded = []
            with torch.inference_mode():
                for start in range(0,len(bag['windows']),config['encoding_chunk_windows']):
                    windows = bag['windows'][start:start+config['encoding_chunk_windows']]
                    x = np.stack([raw[w['window_start']:w['window_stop']] for w in windows])
                    encoded.append(frozen.model.encode(torch.from_numpy(frozen.scaler.transform(x))))
                z = torch.cat(encoded)
                statistics[key] = latent_statistics(z.numpy())
                logits, form = frozen.model.heads(z.mean(0,keepdim=True),torch.tensor([bag['class_index']]))
                parent_prob[key] = form.softmax(1)[0].numpy()
                parent_class[key] = int(logits.argmax(1))
        if n % 100 == 0: print('Encoded source videos',n,'/',len(index['recordings']),flush=True)
    parts = {p:[b for b in index['bags'] if b['partition']==p] for p in ['train','validation']}
    usable = {p:[b for b in parts[p] if b['bag_id'] in statistics] for p in parts}
    baseline = {p:form_metrics(parts[p],parent_prob) for p in parts}
    recognition = {p:classification_metrics([b['class_index'] for b in parts[p]],
        [parent_class.get(b['bag_id'],13) for b in parts[p]],list(range(7))) for p in parts}
    if (baseline['validation']['accuracy'] != chosen['validation']['manual_form']['accuracy']
            or baseline['validation']['macro_f1'] != chosen['validation']['manual_form']['macro_f1']
            or recognition['validation'] != chosen['validation']['recognition']):
        raise ValueError('Frozen full-window diagnosis did not reproduce parent validation')
    keys = [b['bag_id'] for b in index['bags'] if b['bag_id'] in statistics]
    np.savez_compressed(out/'frozen_statistics.npz', bag_ids=np.asarray(keys), statistics=np.stack([statistics[k] for k in keys]))
    scale = fit_statistics_scaler(np.stack([statistics[b['bag_id']] for b in usable['train']]),
                                  partition='train', clip=config['statistics_clip'])
    embeddings = frozen.model.exercise_embedding.weight.detach().numpy().copy()
    model_config = dict(statistics_dim=len(scale['mean']),embedding_dim=embeddings.shape[1],
                        hidden_dim=config['hidden_dim'],dropout=config['dropout'])
    models = {}; histories = {}; all_prob = {}
    for variant in config['variants']:
        random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
        head = FrozenFormHead(**model_config)
        optimizer = torch.optim.AdamW(head.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        arrays = {p:np.stack([statistics[b['bag_id']] for b in usable[p]]) for p in parts}
        inputs = {p:torch.from_numpy(probe_inputs(arrays[p],scale,variant)) for p in parts}
        conditions = {p:torch.from_numpy(embeddings[[b['class_index'] for b in usable[p]]]) for p in parts}
        y = torch.tensor([b['form_target'] for b in usable['train']])
        counts = torch.bincount(y,minlength=2); weights = len(y)/(2*counts.float())
        loader = DataLoader(TensorDataset(inputs['train'],conditions['train'],y),batch_size=config['batch_size'],
                            shuffle=True,generator=torch.Generator().manual_seed(config['seed']))
        history = []; best = -float('inf'); stale = 0
        model_dir = ROOT/'models/form_probe'/run_id/variant; model_dir.mkdir(parents=True)
        path = model_dir/'best.pt'
        for epoch in range(1,config['max_epochs']+1):
            head.train(); losses = []
            for x,e,f in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(head(x,e),f,weight=weights)
                loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),1.); optimizer.step()
                losses.append(float(loss.detach()))
            head.eval()
            with torch.inference_mode():
                probabilities = {p:{b['bag_id']:q for b,q in zip(usable[p],head(inputs[p],conditions[p]).softmax(1).numpy())} for p in parts}
            metrics = {p:form_metrics(parts[p],probabilities[p]) for p in parts}
            history.append(dict(epoch=epoch,loss=float(np.mean(losses)),metrics=metrics))
            score = metrics['validation']['macro_f1']
            if score > best+config['minimum_selection_improvement']:
                best = score; stale = 0
                meta = dict(schema='frozen_encoder_video_form_v1',variant=variant,model_config=model_config,
                    statistics_scaler=scale,frozen_exercise_embeddings=embeddings.tolist(),
                    parent_checkpoint_sha256=chosen['checkpoint_sha256'],source_domain=index['source_domain'],
                    output_unit='complete_source_video',class_schema_version=3,supported_exercise_indices=list(range(7)),
                    epoch=epoch,seed=config['seed'],run_id=run_id,metrics=metrics,
                    runtime_activation_allowed=False,final_test_evaluated=False,provenance_sha256=provenance)
                torch.save(dict(state_dict=head.state_dict(),metadata=meta),path)
                path.with_suffix('.metadata.json').write_text(json.dumps(dict(meta,checkpoint_sha256=sha256(path)),indent=2))
            else: stale += 1
            if stale >= config['early_stopping_patience']: break
        restored = FrozenFormProbe(path,allow_research=True)
        replay = {p:restored.predict_statistics(arrays[p],np.asarray([b['class_index'] for b in usable[p]]),
            source_domain=index['source_domain'],parent_checkpoint_sha256=chosen['checkpoint_sha256']) for p in parts}
        final_probs = {p:{b['bag_id']:q for b,q in zip(usable[p],replay[p])} for p in parts}
        final_metrics = {p:form_metrics(parts[p],final_probs[p]) for p in parts}
        if final_metrics != restored.meta['metrics']: raise ValueError('Form probe reload replay failed')
        models[variant] = dict(best_epoch=restored.meta['epoch'],epochs_run=len(history),metrics=final_metrics,
            checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(path),reload_reproduced=True,
            parameters=sum(p.numel() for p in head.parameters()))
        all_prob[variant] = final_probs; histories[variant] = history
        (out/(variant+'_history.json')).write_text(json.dumps(history,indent=2))
        print(variant,'form accuracy',final_metrics['validation']['accuracy'],'F1',final_metrics['validation']['macro_f1'],flush=True)
    rows = []
    for part,bags in parts.items():
        for b in bags:
            key = b['bag_id']; row = dict(partition=part,bag_id=key,exercise_id=b['exercise_id'],
                subject_group=b['subject_id'],source_path=b['source_path'],reference_form=b['form_target'],
                parent_prediction=int(parent_prob[key].argmax()) if key in parent_prob else 2,**quality[key])
            for variant in models:
                q = all_prob[variant][part].get(key)
                row[variant+'_prediction'] = int(q.argmax()) if q is not None else 2
                row[variant+'_confidence'] = float(q.max()) if q is not None else None
            rows.append(row)
    with (out/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    per_exercise = {}
    for eid in index['supported_exercise_ids']:
        bags = [b for b in parts['validation'] if b['exercise_id']==eid]
        per_exercise[eid] = dict(reference_videos=len(bags),parent=form_metrics(bags,parent_prob),
            variants={v:form_metrics(bags,all_prob[v]['validation']) for v in models})
    curves = {}
    for variant in models:
        curves[variant] = []
        for threshold in [.5,.6,.7,.8,.9,.95]:
            selected = [(b,all_prob[variant]['validation'][b['bag_id']]) for b in usable['validation']
                        if all_prob[variant]['validation'][b['bag_id']].max()>=threshold]
            correct = sum(int(q.argmax())==b['form_target'] for b,q in selected)
            approved = [(b,q) for b,q in selected if q.argmax()==0]
            curves[variant].append(dict(threshold=threshold,decisions=len(selected),coverage=len(selected)/len(parts['validation']),
                classified_accuracy=correct/len(selected) if selected else None,
                all_reference_correct_fraction=correct/len(parts['validation']),
                predicted_correct_precision=sum(b['form_target']==0 for b,q in approved)/len(approved) if approved else None))
    selected = max(models,key=lambda v:models[v]['metrics']['validation']['macro_f1'])
    checks = dict(parent_validation_reproduced=True,parent_state_unchanged=state_digest(frozen.model)==initial_digest,
        parent_checkpoint_unchanged=sha256(checkpoint_path)==chosen['checkpoint_sha256'],
        no_parent_gradients=all(p.grad is None and not p.requires_grad for p in frozen.model.parameters()),
        same_parameter_count=len({m['parameters'] for m in models.values()})==1,
        all_reloads_reproduced=all(m['reload_reproduced'] for m in models.values()),
        test_arrays_unopened=all(r['partition'] in {'train','validation'} for r in index['recordings']))
    report = dict(run_id=run_id,status='completed_frozen_form_development_comparison_not_live_acceptance',
        config=config,parent_run=parent['run_id'],parent_checkpoint_sha256=chosen['checkpoint_sha256'],
        parent_index_sha256=parent['index_sha256'],parent_summary_sha256=sha256(summary_path),
        models=models,parent_form=baseline,frozen_recognition=recognition,per_exercise=per_exercise,
        confidence_curves=curves,selected_variant=selected,checks=checks,
        source_videos={p:len(parts[p]) for p in parts},usable_source_videos={p:len(usable[p]) for p in parts},
        source_group_counts={p:len({b['subject_id'] for b in parts[p]}) for p in parts},
        provenance_sha256=provenance,feature_sha256=feature_hashes,elapsed_s=time.perf_counter()-started,
        environment=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,device='cpu'),
        runtime_activation_allowed=False,final_test_evaluated=False,opened_test_arrays=0,
        limits=config['constraints']+['Statistics discard window order and do not localize anatomical errors',
            'Frozen encoder already selected on this development validation; this is not independent generalization',
            'All windows are encoded for both probes, unlike the parent end-to-end max-eight training recipe'])
    if not all(checks.values()): raise ValueError('Frozen form verification failed')
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    for v,h in histories.items():
        axes[0].plot([x['epoch'] for x in h],[x['metrics']['train']['macro_f1'] for x in h],label=v+' train')
        axes[0].plot([x['epoch'] for x in h],[x['metrics']['validation']['macro_f1'] for x in h],ls='--',label=v+' val')
        axes[1].plot([x['coverage'] for x in curves[v]],[x['classified_accuracy'] for x in curves[v]],marker='o',label=v)
    axes[0].set(xlabel='Epoch',ylabel='Video form Macro-F1',ylim=(0,1))
    axes[1].set(xlabel='Decision coverage',ylabel='Classified-only accuracy',xlim=(0,1),ylim=(0,1))
    for ax in axes: ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.suptitle('Source-local development validation; not live/final-test accuracy')
    fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=150); plt.close(fig)
    latest = out.parent/'latest.json'; temp = latest.with_suffix('.partial')
    temp.write_text(json.dumps(report,indent=2)); temp.replace(latest)
    print('COMPLETE',run_id,'selected',selected,'checks',len(checks),flush=True)


if __name__ == '__main__': main()
