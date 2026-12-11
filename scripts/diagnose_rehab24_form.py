"""Frozen-model TRAIN replay and source observation audit; no fit or val arrays."""
import csv,json,sys,time,uuid
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.repetition_core import validate_core_index
from ai_fitness_coach.data.rehab24_diagnostics import camera_orientation,observation_summary,form_errors,first_source_pairs
from ai_fitness_coach.inference.repetition_core import RepetitionCoreCheckpoint
from ai_fitness_coach.features.quality import JOINT_INDEX
from ai_fitness_coach.features.form_geometry import geometry_channels
from train_temporal_bags import Bags,collate


def read_csv(path,delimiter=','):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream,delimiter=delimiter))


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def render_pair(pair,out,fractions,records):
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from ai_fitness_coach.ui.skeleton import draw_skeleton,visible_landmarks
    fig,axes=plt.subplots(2,3,figsize=(12,7));evidence=[]
    for i,b in enumerate(pair):
        rec=records[b['feature_path']];source=ROOT/b['source_path'];cache=ROOT/rec['native_pose_path']
        if sha256(source)!=b['source_sha256']:raise ValueError('Visual source hash changed')
        with np.load(cache,allow_pickle=False) as poses:image=poses['image_landmarks'];detected=poses['pose_detected']
        cap=cv2.VideoCapture(str(source));frames=[]
        try:
            if not cap.isOpened():raise ValueError('Cannot open TRAIN visual source')
            for j,fraction in enumerate(fractions):
                start,stop=b['core']['core_start'],b['core']['core_stop'];frame_index=start+int(round((stop-start-1)*fraction))
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index);ok,frame=cap.read()
                actual=int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))-1
                if not ok or actual!=frame_index or not start<=actual<stop:raise ValueError('Visual frame/core mismatch')
                points=image[actual] if detected[actual] else None;draw_skeleton(frame,points,visible_landmarks(points))
                axes[i,j].imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));axes[i,j].axis('off')
                axes[i,j].set_title(('source correct' if b['form_target']==0 else 'source incorrect')+' | frame '+str(actual),fontsize=10)
                frames.append(dict(fraction=fraction,frame_index=actual,pose_detected=bool(detected[actual])))
        finally:cap.release()
        evidence.append(dict(bag_id=b['bag_id'],partition='train',source_path=b['source_path'],source_sha256=b['source_sha256'],
                             native_pose_path=rec['native_pose_path'],frames=frames,source_form=b['source_form']))
    name=pair[0]['exercise_id']+'_'+pair[0]['source_camera_view']+'.png'
    fig.suptitle(pair[0]['exercise_id']+' / '+pair[0]['source_camera_view']+' / '+pair[0]['subject_id']+
                 '\nTRAIN repetition source labels; sampled frames are not frame-form GT')
    fig.tight_layout();fig.savefig(out/name,dpi=120);plt.close(fig)
    return dict(image_path=(out/name).relative_to(ROOT).as_posix(),records=evidence)


def run():
    started=time.perf_counter();config_path=ROOT/'configs/rehab24_form_diagnostics.json';config=json.loads(config_path.read_text())
    parent_path=ROOT/config['parent_summary'];parent=json.loads(parent_path.read_text());index_path=ROOT/parent['index_path'];index=json.loads(index_path.read_text())
    validate_core_index(index)
    if sha256(index_path)!=parent['index_sha256']:raise ValueError('Frozen source index changed')
    train=[dict(b) for b in index['bags'] if b['partition']=='train'];records={r['feature_path']:r for r in index['recordings'] if r['partition']=='train'}
    if any(b['feature_path'] not in records for b in train):raise ValueError('Training source mismatch')
    raw_labels=read_csv(ROOT/'data/raw/rehab24/metadata/Segmentation.csv',';')
    labels={(r['video_id'],int(r['first_frame']),int(r['last_frame'])):r for r in raw_labels}
    profiles={p['id']:p for p in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
    train_arrays={};feature_hashes={};pose_hashes={}
    for p,r in records.items():
        if r['partition']!='train':raise ValueError('No validation coordinates in diagnostics')
        if sha256(ROOT/p)!=r['feature_sha256']:raise ValueError('Feature hash changed')
        train_arrays[p]=np.load(ROOT/p,mmap_mode='r',allow_pickle=False);feature_hashes[p]=r['feature_sha256']
        pose_hashes[r['native_pose_path']]=sha256(ROOT/r['native_pose_path'])
    observations={};joint_rows=[]
    for b in train:
        record=b['capture_group_id'].split(':',1)[1];raw=labels[(record,b['source_first_frame'],b['source_last_frame'])]
        b['source_orientation']=raw['cam17_orientation'];b['camera_orientation']=camera_orientation(raw['cam17_orientation'],b['source_camera_view'])
        if b['form_target']!=1-int(raw['correctness']):raise ValueError('Source form changed')
        b['source_start_fraction']=b['source_first_frame']/b['native_frames']
        observed=observation_summary(train_arrays[b['feature_path']],profiles[b['exercise_id']],b,minimum_fraction=config['minimum_same_chain_fraction'])
        observations[b['bag_id']]=dict(bag_id=b['bag_id'],exercise_id=b['exercise_id'],subject_id=b['subject_id'],
                                      source_camera_view=b['source_camera_view'],camera_orientation=b['camera_orientation'],source_subtype=b['source_subtype'],
                                      form_target=b['form_target'],source_start_fraction=b['source_start_fraction'],**observed)
        if b['windows']:
            x=train_arrays[b['feature_path']];used=np.unique(np.concatenate([np.arange(w['window_start'],w['window_stop']) for w in b['windows']]))
            valid=(x[used,132:165]>.5)&(x[used,313:314]>.5)
            joints=sorted({name for chain in profiles[b['exercise_id']]['measurement_joint_sets'].values() for name in chain})
            for name in joints:joint_rows.append(dict(bag_id=b['bag_id'],exercise_id=b['exercise_id'],camera_orientation=b['camera_orientation'],joint=name,
                                                       frames=len(used),missing_frames=int((~valid[:,JOINT_INDEX[name]]).sum())))
    torch.set_num_threads(index['settings']['cpu_threads']);predictions=[];train_metrics={}
    for arch,result in parent['results'].items():
        loaded=RepetitionCoreCheckpoint(ROOT/result['checkpoint'],allow_research=True)
        arrays={p:loaded.scaler.transform(x) for p,x in train_arrays.items()}
        loader=DataLoader(Bags(train,arrays,index['settings']),batch_size=32,collate_fn=collate);inferred={}
        with torch.inference_mode():
            for x,owners,y,f,ids in loader:
                logits,form=loaded.model.forward_bags(x,owners,len(y),y,chunk_size=128)
                for i,key in enumerate(ids):inferred[key]=(int(logits[i].argmax()),int(form[i].argmax()))
        rows=[]
        for b in train:
            pred=inferred.get(b['bag_id'],(13,2));o=observations[b['bag_id']]
            rows.append(dict(architecture=arch,partition='train',bag_id=b['bag_id'],exercise_id=b['exercise_id'],subject_id=b['subject_id'],
                             source_camera_view=b['source_camera_view'],camera_orientation=b['camera_orientation'],source_subtype=b['source_subtype'],
                             extra_person_flag=b['source_extra_person_flag'],truth_form=b['form_target'],predicted_form=pred[1],
                             truth_exercise=b['class_index'],predicted_exercise=pred[0],has_eligible_window=o['has_eligible_window']))
        train_metrics[arch]=form_errors(rows,'predicted_form');predictions.extend(rows)
        print('TRAIN replay',arch,train_metrics[arch],flush=True)
    frozen=read_csv(parent_path.parent/'validation_predictions.csv')
    refs={b['bag_id']:b for b in index['bags'] if b['partition']=='validation'}
    validation_rows=[]
    for row in frozen:
        b=refs[row['bag_id']];raw=labels[(b['capture_group_id'].split(':',1)[1],b['source_first_frame'],b['source_last_frame'])]
        validation_rows.append(dict(architecture=row['architecture'],partition='validation',bag_id=b['bag_id'],exercise_id=b['exercise_id'],subject_id=b['subject_id'],
                                   source_camera_view=b['source_camera_view'],camera_orientation=camera_orientation(raw['cam17_orientation'],b['source_camera_view']),
                                   source_subtype=b['source_subtype'],extra_person_flag=b['source_extra_person_flag'],truth_form=int(row['truth_form']),
                                   predicted_form=int(row['predicted_manual_form']),truth_exercise=int(row['truth_exercise']),predicted_exercise=int(row['predicted_exercise'])))
    cells=[]
    for partition,all_rows in [('train',predictions),('validation',validation_rows)]:
        for arch in parent['results']:
            for e in index['supported_exercise_ids']:
                selected=[r for r in all_rows if r['architecture']==arch and r['exercise_id']==e]
                groups={'all':selected}
                for key in ['subject_id','camera_orientation','source_subtype','extra_person_flag']:
                    for value in sorted({r[key] for r in selected}):groups[key+':'+str(value)]=[r for r in selected if r[key]==value]
                if partition=='train':
                    for value in [True,False]:groups['has_form_evidence:'+str(value)]=[r for r in selected if r['has_eligible_window']==value]
                for key,rows in groups.items():
                    if rows:cells.append(dict(partition=partition,architecture=arch,exercise_id=e,group=key,**form_errors(rows,'predicted_form')))
    visibility=[]
    for e in index['supported_exercise_ids']:
        for view in sorted({o['camera_orientation'] for o in observations.values() if o['exercise_id']==e}):
            rows=[o for o in observations.values() if o['exercise_id']==e and o['camera_orientation']==view]
            visibility.append(dict(exercise_id=e,camera_orientation=view,references=len(rows),windows=sum(o['windows'] for o in rows),
                                   eligible_windows=sum(o['eligible_windows'] for o in rows),views_with_form_evidence=sum(o['has_eligible_window'] for o in rows),
                                   annotated_side_views_with_evidence=sum(o['annotated_side_has_evidence'] is True for o in rows),
                                   source_correct=sum(o['form_target']==0 for o in rows),source_incorrect=sum(o['form_target']==1 for o in rows)))
    order=[]
    for e in index['supported_exercise_ids']:
        for label in [0,1]:
            rows=[b for b in train if b['exercise_id']==e and b['form_target']==label]
            order.append(dict(exercise_id=e,form_target=label,references=len(rows),median_source_start_fraction=float(np.median([b['source_start_fraction'] for b in rows]))))
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/rehab24_form_diagnostics'/run_id;out.mkdir(parents=True);(out/'visuals').mkdir()
    visuals=[];unavailable=[]
    for e,camera in config['visual_cells']:
        pair=first_source_pairs(train,e,camera)
        if pair is None:unavailable.append([e,camera]);continue
        visuals.append(render_pair(pair,out/'visuals',config['visual_fractions'],records))
    write_csv(out/'train_predictions.csv',predictions);write_csv(out/'error_cells.csv',cells);write_csv(out/'joint_missing.csv',joint_rows)
    (out/'observations.json').write_text(json.dumps(observations,indent=2))
    files=['configs/rehab24_form_diagnostics.json','scripts/diagnose_rehab24_form.py','src/ai_fitness_coach/data/rehab24_diagnostics.py',
           'src/ai_fitness_coach/data/form_observation.py','configs/exercises.json','data/raw/rehab24/metadata/Segmentation.csv']
    inputs={config['parent_summary']:sha256(parent_path),parent['index_path']:sha256(index_path),
            (parent_path.parent/'validation_predictions.csv').relative_to(ROOT).as_posix():sha256(parent_path.parent/'validation_predictions.csv')}
    for result in parent['results'].values():inputs[result['checkpoint']]=sha256(ROOT/result['checkpoint'])
    summary=dict(run_id=run_id,status='completed_diagnostics_no_new_fit',settings=config,train_references=len(train),training_coordinate_recordings=len(train_arrays),
                 train_metrics=train_metrics,visibility_cells=visibility,label_order_train=order,visual_review=visuals,unavailable_visual_cells=unavailable,
                 validation_coordinate_arrays_opened=0,test_coordinate_arrays_opened=0,new_model_fits=0,runtime_activation_allowed=False,
                 feature_sha256=feature_hashes,native_pose_sha256=pose_hashes,input_sha256=inputs,
                 provenance_sha256={p:sha256(ROOT/p) for p in files},source_registry_sha256=sha256(ROOT/'results/source_model_registry.json'),
                 elapsed_s=time.perf_counter()-started,limits=config['constraints'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2));(out.parent/'latest.json').write_text(json.dumps(dict(run_id=run_id,summary_path=(out/'summary.json').relative_to(ROOT).as_posix()),indent=2))
    print('COMPLETE',run_id,'visuals',len(visuals),flush=True)


if __name__=='__main__':run()
