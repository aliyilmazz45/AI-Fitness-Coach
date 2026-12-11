"""TRAIN visibility and matched-source effects; frozen-error stratification only."""
from pathlib import Path
import csv
import json
import sys
import uuid
from datetime import datetime,timezone
from collections import defaultdict
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.data.form_diagnostics import visibility_diagnosis,match_source_pairs,paired_feature_effect
from ai_fitness_coach.features.form_geometry import geometry_channels,CHANNELS
from ai_fitness_coach.ui.skeleton import draw_skeleton,visible_landmarks


def read_csv(path):
    with Path(path).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def error_counts(rows,prediction_key):
    y=np.array([int(r['reference_form']) for r in rows]);pred=np.array([int(r[prediction_key]) for r in rows])
    decided=pred!=2;bad=y==1;approved=pred==0
    return dict(videos=len(rows),decisions=int(decided.sum()),correct=int((pred==y).sum()),
        all_accuracy=float((pred==y).mean()),coverage=float(decided.mean()),
        classified_accuracy=float((pred[decided]==y[decided]).mean()) if decided.any() else None,
        source_incorrect=int(bad.sum()),false_correct=int((approved&bad).sum()),
        false_correct_rate=float((approved&bad).sum()/bad.sum()) if bad.any() else None)


def render_pair(pair,out,profile,feature_records,fractions):
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    correct,incorrect=pair;fig,axes=plt.subplots(2,4,figsize=(14,8))
    evidence=[]
    for row,record in enumerate([correct,incorrect]):
        source=ROOT/record['source_path'];f=feature_records[record['source_path']]
        if sha256(source)!=record['source_sha256']:raise ValueError('Visual source changed')
        cache=ROOT/'data/interim/rgb_pose_cache'/(f['pose_cache_key']+'.npz')
        if sha256(cache)!=f['pose_cache_sha256']:raise ValueError('Native pose cache changed')
        with np.load(cache,allow_pickle=False) as data:
            image=data['image_landmarks'];detected=data['pose_detected']
        capture=cv2.VideoCapture(str(source));snapshots=[]
        try:
            if not capture.isOpened():raise RuntimeError('Cannot open TRAIN visual source')
            for col,fraction in enumerate(fractions):
                target=int(round((len(image)-1)*fraction));capture.set(cv2.CAP_PROP_POS_FRAMES,target)
                ok,frame=capture.read()
                if not ok:raise RuntimeError('Cannot decode TRAIN visual sample')
                actual=int(round(capture.get(cv2.CAP_PROP_POS_FRAMES)))-1
                if not 0<=actual<len(image) or abs(actual-target)>1:raise ValueError('Unreliable frame seek for pose overlay')
                points=image[actual] if detected[actual] else None
                draw_skeleton(frame,points,visible_landmarks(points))
                axes[row,col].imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));axes[row,col].axis('off')
                label='source correct' if record['form_target']==0 else 'source incorrect'
                axes[row,col].set_title(f'{label} | frame {actual}\ncore {record["core_fraction"]:.0%}',fontsize=9)
                snapshots.append(dict(requested_fraction=fraction,frame_index=actual,pose_detected=bool(detected[actual])))
        finally:capture.release()
        raw=np.load(ROOT/record['feature_path'],mmap_mode='r',allow_pickle=False)
        channels,_=geometry_channels(raw);angle='knee' if record['exercise_id']=='E01' else 'elbow'
        for side in ['left','right']:
            axes[row,3].plot(np.arange(len(raw))/20,channels[side+'_'+angle],label=side,lw=.8)
        axes[row,3].set(xlabel='Source time (s)',ylabel=angle+' (degrees)',ylim=(0,185));axes[row,3].legend(fontsize=8)
        axes[row,3].grid(alpha=.2)
        evidence.append(dict(bag_id=record['bag_id'],partition=record['partition'],source_path=record['source_path'],
            source_sha256=record['source_sha256'],pose_cache_sha256=f['pose_cache_sha256'],snapshots=snapshots))
    eid=correct['exercise_id'];view=correct['camera_view'];name=eid+'_'+view+'.png'
    fig.suptitle(eid+' / '+view+' / '+correct['source_subject_id']+
        '\nTRAIN source video labels; snapshots are not frame-form GT; videos are not synchronized',fontsize=11)
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(out/name,dpi=110);plt.close(fig)
    return dict(exercise_id=eid,camera_view=view,image_path=(out/name).relative_to(ROOT).as_posix(),
                source_subject_id=correct['source_subject_id'],records=evidence)


def main():
    started=time.perf_counter();config_path=ROOT/'configs/form_diagnostics.json'
    config=json.loads(config_path.read_text());index_path=ROOT/config['source_index']
    index=json.loads(index_path.read_text());validate_bag_index(index)
    if index['protocol']!='seven_bag_pilot':raise ValueError('Seven diagnostic only')
    geometry_path=ROOT/config['geometry_summary'];geometry=json.loads(geometry_path.read_text())
    geometry_dir=geometry_path.parent
    if sha256(index_path)!=geometry['settings']['parent_index_sha256']:raise ValueError('Source index mismatch')
    manifest={r['local_path']:r for r in read_csv(ROOT/config['source_manifest'])}
    descriptors=json.loads((geometry_dir/'descriptors.json').read_text())
    by_id={r['bag_id']:r for r in descriptors}
    catalog=json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))
    profiles={p['id']:p for p in catalog['exercises']}
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/form_source_diagnostics'/run_id;out.mkdir(parents=True)
    (out/'protocol.json').write_text(json.dumps(config,indent=2))
    inputs={config['source_index']:sha256(index_path),config['geometry_summary']:sha256(geometry_path),
        config['parent_predictions']:sha256(ROOT/config['parent_predictions']),
        config['source_manifest']:sha256(ROOT/config['source_manifest']),
        (geometry_dir/'descriptors.json').relative_to(ROOT).as_posix():sha256(geometry_dir/'descriptors.json')}
    code=['configs/form_diagnostics.json','scripts/diagnose_form_sources.py','src/ai_fitness_coach/data/form_diagnostics.py',
          'src/ai_fitness_coach/features/form_geometry.py','src/ai_fitness_coach/ui/skeleton.py','configs/exercises.json']
    provenance={p:sha256(ROOT/p) for p in code}
    train=[];visibility={};feature_hashes={}
    for b in index['bags']:
        if b['partition']!='train':continue
        d=by_id[b['bag_id']];source=manifest[b['source_path']]
        if source['sha256']!=b['source_sha256'] or source['conservative_subject_group']!=b['subject_id']:
            raise ValueError('Source metadata/index group mismatch')
        feature=ROOT/b['feature_path']
        if sha256(feature)!=b['feature_sha256']:raise ValueError('Changed source features')
        feature_hashes[b['feature_path']]=b['feature_sha256']
        raw=np.load(feature,mmap_mode='r',allow_pickle=False)
        quality=visibility_diagnosis(raw,profiles[b['exercise_id']],partition=b['partition'])
        if abs(quality['core_fraction']-d['core_fraction'])>1e-12:raise ValueError('Frozen core fraction not reproduced')
        visibility[b['bag_id']]=quality
        train.append(dict(d,source_subject_id=source['subject_id'],camera_view=source['camera_view'],source_sha256=source['sha256']))
    pairs,pair_qa=match_source_pairs(train)
    cells=[]
    for eid in CHANNELS:
        for view in ['front','diagonal','side']:
            rows=[r for r in train if r['exercise_id']==eid and r['camera_view']==view]
            if not rows:continue
            samples=[visibility[r['bag_id']] for r in rows];frames=sum(q['frames'] for q in samples)
            missing=defaultdict(int);blocked=defaultdict(int)
            for q in samples:
                for joint,count in q['missing_by_joint'].items():missing[joint]+=count
                for joint,count in q['blocked_frame_missing_by_joint'].items():blocked[joint]+=count
            cells.append(dict(exercise_id=eid,camera_view=view,videos=len(rows),source_groups=len({r['subject_group'] for r in rows}),
                mean_core_fraction=float(np.mean([r['core_fraction'] for r in rows])),
                geometry_observable_videos=sum(r['observable'] for r in rows),
                mean_core_by_third=np.mean([q['core_fraction_by_third'] for q in samples],axis=0).tolist(),
                missing_fraction_by_joint={j:n/frames for j,n in missing.items()},
                blocked_frame_missing_by_joint=dict(blocked),
                mean_longest_missing_s=float(np.mean([q['longest_missing_run_frames']/20 for q in samples])),
                form_counts={str(label):sum(r['form_target']==label for r in rows) for label in [0,1]}))
    effects=[]
    for eid in CHANNELS:
        names=next(r['feature_names'] for r in train if r['exercise_id']==eid)
        for view in ['all','front','diagonal','side']:
            selected=[pair for pair in pairs if pair[0]['exercise_id']==eid and (view=='all' or pair[0]['camera_view']==view)]
            for i,name in enumerate(names):
                effect=paired_feature_effect(selected,i)
                qualified=(effect['pairs']>=config['minimum_paired_examples']
                    and effect['direction_consistency'] is not None and effect['direction_consistency']>=config['minimum_direction_consistency']
                    and effect['robust_effect'] is not None and abs(effect['robust_effect'])>=config['minimum_absolute_robust_effect'])
                effects.append(dict(exercise_id=eid,camera_view=view,feature_name=name,**effect,train_signal_candidate=qualified))
    write_csv(out/'paired_feature_effects.csv',effects)
    parent=read_csv(ROOT/config['parent_predictions'])
    frozen_geometry=read_csv(geometry_dir/'validation_predictions.csv')
    errors=[]
    for partition in ['train','validation']:
        for eid in CHANNELS:
            for view in ['all','front','diagonal','side']:
                rows=[r for r in parent if r['partition']==partition and r['exercise_id']==eid
                    and (view=='all' or manifest[r['source_path']]['camera_view']==view)]
                if rows:errors.append(dict(partition=partition,exercise_id=eid,camera_view=view,model='parent_gru',**error_counts(rows,'parent_prediction')))
    for eid in CHANNELS:
        for view in ['all','front','diagonal','side']:
            rows=[r for r in frozen_geometry if r['exercise_id']==eid and (view=='all' or manifest[r['source_path']]['camera_view']==view)]
            for name,key in [('geometry','baseline_prediction'),('geometry_tolerance','tolerance_prediction')]:
                if rows:errors.append(dict(partition='validation',exercise_id=eid,camera_view=view,model=name,**error_counts(rows,key)))
    write_csv(out/'frozen_errors_by_view.csv',errors)
    feature_inventory=json.loads((ROOT/'results/temporal_rgb_features/latest.json').read_text())
    features_by_source={r['source_path']:r for r in feature_inventory['records']}
    visuals=[];unavailable=[]
    visual_dir=out/'visual_review';visual_dir.mkdir()
    for eid,view in config['visual_review_cells']:
        candidates=[p for p in pairs if p[0]['exercise_id']==eid and p[0]['camera_view']==view]
        if not candidates:unavailable.append([eid,view]);continue
        # Source-order choice only, before examining rendered images or validation errors.
        selected=min(candidates,key=lambda p:p[0]['source_path'])
        visuals.append(render_pair(selected,visual_dir,profiles[eid],features_by_source,config['visual_sample_fractions']))
    priority=[]
    for eid in CHANNELS:
        candidates=[e for e in effects if e['exercise_id']==eid and e['camera_view']=='all' and e['train_signal_candidate']]
        candidates.sort(key=lambda e:(-abs(e['robust_effect']),e['feature_name']))
        priority.append(dict(exercise_id=eid,qualified_train_features=len(candidates),top_train_features=candidates[:3],
            no_cross_view_sign_guarantee=True))
    checks=dict(training_coordinates_only=all(r['partition']=='train' for r in train),
        exact_train_inventory={r['bag_id'] for r in train}=={b['bag_id'] for b in index['bags'] if b['partition']=='train'},
        no_pair_ambiguity=pair_qa['ambiguous_source_cells']==0,
        visual_sources_train_only=all(r['partition']=='train' for v in visuals for r in v['records']),
        no_new_inference_or_training=True,source_labels_unchanged=True)
    report=dict(run_id=run_id,status='source_diagnostics_only_no_new_model',settings=config,input_sha256=inputs,
        provenance_sha256=provenance,training_feature_sha256=feature_hashes,training_videos=len(train),
        source_pair_qa=pair_qa,visibility_cells=cells,train_feature_priorities=priority,visual_review=visuals,
        unavailable_visual_cells=unavailable,checks=checks,elapsed_s=time.perf_counter()-started,
        validation_coordinate_arrays_opened=0,test_coordinate_arrays_opened=0,new_model_fits=0,
        runtime_activation_allowed=False,limits=config['constraints'])
    if not all(checks.values()):raise ValueError('Source diagnostic consistency failed')
    (out/'visibility_per_video.json').write_text(json.dumps(visibility,indent=2,allow_nan=False))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    latest=out.parent/'latest.json';temp=latest.with_suffix('.partial');temp.write_text(json.dumps(report,indent=2,allow_nan=False));temp.replace(latest)
    print('COMPLETE',run_id,'train',len(train),'pairs',pair_qa,'visuals',len(visuals),flush=True)


if __name__=='__main__':main()
