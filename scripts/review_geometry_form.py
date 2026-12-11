"""One fixed source-video geometry diagnostic and TRAIN-OOF tolerance protocol."""
from pathlib import Path
import sys
import json
import csv
import uuid
from datetime import datetime,timezone
from collections import Counter
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import sklearn
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.form_geometry import summarize_geometry,CHANNELS
from ai_fitness_coach.analysis.form_tolerance import select_abstention_policy,tolerance_decisions
from ai_fitness_coach.analysis.geometry_form_model import fit_video_scaler,scale_videos,correct_probabilities,VideoGeometryFormModel
from train_temporal import classification_metrics


def measure(y, decision):
    y=np.asarray(y);pred=np.asarray(decision);known=pred!=2
    approved=pred==0;rejected=pred==1;bad=y==1
    return dict(**classification_metrics(y.tolist(),pred.tolist(),[0,1]),reference_videos=len(y),
        decisions=int(known.sum()),coverage=float(known.mean()),
        classified_accuracy=float((y[known]==pred[known]).mean()) if known.any() else None,
        false_correct_videos=int((approved&bad).sum()),
        false_correct_rate=float((approved&bad).sum()/bad.sum()) if bad.any() else None,
        correct_precision=float((y[approved]==0).mean()) if approved.any() else None,
        incorrect_precision=float((y[rejected]==1).mean()) if rejected.any() else None)


def fit_model(x,y,settings):
    if set(y)!={0,1}:raise ValueError('Both source form labels required for training')
    scaler=fit_video_scaler(x,partition='train')
    classifier=LogisticRegression(C=settings['regularization_c'],class_weight='balanced',solver='liblinear',
        max_iter=settings['max_iter'],random_state=settings['seed'])
    classifier.fit(scale_videos(x,scaler),y)
    if classifier.n_iter_.max()>=settings['max_iter']:raise ValueError('Geometry fit did not converge')
    return dict(scaler=scaler,coefficient=classifier.coef_[0].tolist(),intercept=float(classifier.intercept_[0]))


def run():
    started=time.perf_counter();settings_path=ROOT/'configs/geometry_form.json'
    settings=json.loads(settings_path.read_text())
    path=ROOT/settings['parent_index']
    if sha256(path)!=settings['parent_index_sha256']:raise ValueError('Frozen source index changed')
    index=json.loads(path.read_text());validate_bag_index(index)
    if index['protocol']!='seven_bag_pilot':raise ValueError('Seven source-only experiment')
    for p,d in index['provenance_sha256'].items():
        if sha256(ROOT/p)!=d:raise ValueError('Source preparation changed: '+p)
    catalog=json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))
    profiles={p['id']:p for p in catalog['exercises']}
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/geometry_form'/run_id;out.mkdir(parents=True)
    (out/'protocol.json').write_text(json.dumps(settings,indent=2))
    (out/'index.json').write_bytes(path.read_bytes())
    code=['scripts/review_geometry_form.py','configs/geometry_form.json','configs/exercises.json',
          'src/ai_fitness_coach/features/form_geometry.py','src/ai_fitness_coach/analysis/form_tolerance.py',
          'src/ai_fitness_coach/analysis/geometry_form_model.py']
    provenance={p:sha256(ROOT/p) for p in code};descriptors=[];feature_hashes={}
    for n,b in enumerate(index['bags'],1):
        if b['partition'] not in {'train','validation'}:raise ValueError('Final-test coordinate access forbidden')
        feature=ROOT/b['feature_path']
        if sha256(feature)!=b['feature_sha256']:raise ValueError('Changed feature file')
        feature_hashes[b['feature_path']]=b['feature_sha256']
        x=np.load(feature,mmap_mode='r',allow_pickle=False)
        vector,quality=summarize_geometry(x,profiles[b['exercise_id']],settings)
        descriptors.append(dict(bag_id=b['bag_id'],exercise_id=b['exercise_id'],source_path=b['source_path'],
            feature_path=b['feature_path'],partition=b['partition'],subject_group=b['subject_id'],
            form_target=b['form_target'],vector=[float(v) if np.isfinite(v) else None for v in vector],**quality))
        if n%200==0:print('Geometry videos',n,'/',len(index['bags']),flush=True)
    (out/'descriptors.json').write_text(json.dumps(descriptors,indent=2))
    fitted={};train_diagnostics={};fold_rows=[];angle_ranges={}
    # Complete all TRAIN fits and threshold selections before evaluating validation.
    for eid in CHANNELS:
        rows=[r for r in descriptors if r['exercise_id']==eid and r['partition']=='train']
        x=np.asarray([r['vector'] for r in rows],float);y=np.array([r['form_target'] for r in rows])
        observable=np.array([r['observable'] for r in rows]);groups=np.array([r['subject_group'] for r in rows])
        oof=np.full(len(rows),np.nan);folds=GroupKFold(n_splits=settings['group_folds'])
        for fold,(train,val) in enumerate(folds.split(x,y,groups)):
            fit=train[observable[train]];infer=val[observable[val]]
            if set(groups[train])&set(groups[val]):raise ValueError('OOF group leakage')
            model=fit_model(x[fit],y[fit],settings)
            if len(infer):oof[infer]=correct_probabilities(x[infer],model)
            fold_rows.extend(dict(exercise_id=eid,bag_id=rows[i]['bag_id'],subject_group=rows[i]['subject_group'],fold=fold,
                reference_form=int(y[i]),observable=bool(observable[i]),
                correct_probability=float(oof[i]) if np.isfinite(oof[i]) else None) for i in val)
        policy=select_abstention_policy(y,oof,settings)
        model=fit_model(x[observable],y[observable],settings)
        model.update(policy=policy,feature_names=rows[0]['feature_names'])
        fitted[eid]=model
        base=np.where(np.isfinite(oof),np.where(oof>=.5,0,1),2)
        train_diagnostics[eid]=dict(oof_baseline=measure(y,base),oof_tolerance=measure(y,tolerance_decisions(oof,policy)),
            policy=policy,source_groups=len(set(groups)),observable_videos=int(observable.sum()))
        ranges={}
        for channel in CHANNELS[eid]:
            correct=[r['channels'][channel] for r in rows if r['form_target']==0 and r['channels'][channel]['q10'] is not None]
            if correct:
                ranges[channel]=dict(unit=correct[0]['unit'],correct_train_videos=len(correct),
                    central_low=float(np.quantile([c['q10'] for c in correct],.25)),
                    central_high=float(np.quantile([c['q90'] for c in correct],.75)),
                    natural_low=float(np.quantile([c['q10'] for c in correct],.05)),
                    natural_high=float(np.quantile([c['q90'] for c in correct],.95)),
                    interpretation='Observed correct-video distribution; not certified form bounds')
        angle_ranges[eid]=ranges
    with (out/'train_group_folds.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(fold_rows[0]));writer.writeheader();writer.writerows(fold_rows)
    artifact=dict(schema='geometry_video_form_v1',class_schema_version=3,output_unit='complete_source_video',
        source_domain=settings['source_domain'],models=fitted,settings=settings,run_id=run_id,
        runtime_activation_allowed=False,final_test_evaluated=False,provenance_sha256=provenance,
        parent_index_sha256=settings['parent_index_sha256'],classifier_is_deep_learning=False)
    model_dir=ROOT/'models/geometry_form'/run_id;model_dir.mkdir(parents=True)
    model_path=model_dir/'model.json';model_path.write_text(json.dumps(artifact,indent=2))
    restored=VideoGeometryFormModel(json.loads(model_path.read_text()),allow_research=True)
    predictions=[];validation={}
    for eid in CHANNELS:
        rows=[r for r in descriptors if r['exercise_id']==eid and r['partition']=='validation']
        x=np.asarray([r['vector'] for r in rows],float);y=np.array([r['form_target'] for r in rows])
        mask=np.array([r['observable'] for r in rows]);p,d=restored.predict_vectors(x,mask,eid,source_domain=settings['source_domain'])
        base=np.where(np.isfinite(p),np.where(p>=.5,0,1),2)
        validation[eid]=dict(baseline=measure(y,base),tolerance=measure(y,d),observable_videos=int(mask.sum()))
        for r,prob,b,pred in zip(rows,p,base,d):
            predictions.append(dict(bag_id=r['bag_id'],exercise_id=eid,subject_group=r['subject_group'],
                source_path=r['source_path'],reference_form=r['form_target'],observable=r['observable'],
                core_fraction=r['core_fraction'],correct_probability=float(prob) if np.isfinite(prob) else None,
                baseline_prediction=int(b),tolerance_prediction=int(pred)))
    with (out/'validation_predictions.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
    y=[r['reference_form'] for r in predictions]
    aggregate=dict(baseline=measure(y,[r['baseline_prediction'] for r in predictions]),
                   tolerance=measure(y,[r['tolerance_prediction'] for r in predictions]))
    report=dict(run_id=run_id,status='source_video_geometry_diagnostic_not_live_acceptance',settings=settings,
        train_oof=train_diagnostics,validation=validation,validation_aggregate=aggregate,
        correct_train_angle_ranges=angle_ranges,source_videos=dict(Counter(r['partition'] for r in descriptors)),
        model_path=model_path.relative_to(ROOT).as_posix(),model_sha256=sha256(model_path),
        provenance_sha256=provenance,feature_sha256=feature_hashes,elapsed_s=time.perf_counter()-started,
        final_test_evaluated=False,opened_test_arrays=0,runtime_activation_allowed=False,
        environment=dict(python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__),
        limitations=settings['constraints']+['OOF threshold calibration is TRAIN development, not an independent guarantee',
            'Video summaries use entire source videos and their within-video quantiles; they are not live causal phase estimates',
            'No localized error type or frame/repetition form ground truth is inferred'])
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids=list(CHANNELS);fig,axes=plt.subplots(1,2,figsize=(11,4));pos=np.arange(7)
    for offset,key in [(-.18,'baseline'),(.18,'tolerance')]:
        axes[0].bar(pos+offset,[validation[e][key]['false_correct_rate'] for e in ids],width=.35,label=key)
        axes[1].bar(pos+offset,[validation[e][key]['coverage'] for e in ids],width=.35,label=key)
    for ax in axes:ax.set_xticks(pos,ids);ax.set_ylim(0,1);ax.legend();ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('False correct / all source-incorrect videos');axes[1].set_ylabel('Decision coverage')
    fig.suptitle('Source-local validation; thresholds calibrated on grouped TRAIN OOF only')
    fig.tight_layout();fig.savefig(out/'tolerance_tradeoff.png',dpi=150);plt.close(fig)
    latest=out.parent/'latest.json';temp=latest.with_suffix('.partial');temp.write_text(json.dumps(report,indent=2));temp.replace(latest)
    print('COMPLETE',run_id,json.dumps(aggregate),flush=True)


if __name__=='__main__':run()
