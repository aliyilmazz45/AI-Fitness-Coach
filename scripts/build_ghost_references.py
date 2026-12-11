"""Build local static guides from source-correct, provisional-train examples.

Not an anatomical validation or ground-truth start-pose generator. No test-fold
references, training, custom recordings or new downloads are used.
"""
import csv
import json
from pathlib import Path
import sys
import importlib.metadata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.features.quality import JOINT_INDEX, joint_validity
from pilot_pose_features import extract_rgb, digest


def read(name):
    with (ROOT/'results/g4_data_audit'/name).open(encoding='utf-8',newline='') as h:
        return list(csv.DictReader(h))


def build():
    catalog_path=ROOT/'configs/exercises.json'
    catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
    profiles={e['id']:e for e in catalog['exercises']}
    with (ROOT/'results/g6_group_review/source_local_proposals.csv').open(encoding='utf-8',newline='') as h:
        train={r['local_path'] for r in csv.DictReader(h) if r['proposed_partition']=='train'}
    reps=read('repetition_view_manifest.csv')
    candidates={key:[] for key in profiles}

    def collect(meta,image,world,indices,pixel_xy=False):
        source=meta['source'];ex=meta['exercise_id']
        if source['local_path'] not in train:return
        if pixel_xy:
            valid=np.isfinite(image).all(axis=2)&(image[:,:,3]>=0.7)
            xy=image[:,:,:2].copy()
        else:
            valid=joint_validity(image,coordinate_space='image_normalized_xy')
            xy=image[:,:,:2]*np.array(meta['decoded_image_width_height'])
        valid &= joint_validity(world,coordinate_space='world_xyz')
        correct_intervals=[r for r in reps if r['local_path']==source['local_path'] and r['form_label']=='correct' and r['interval_check']=='in_bounds']
        for i,index in enumerate(indices):
            rep=None
            if source['source_id']=='seven':
                if source.get('form_label')!='correct':continue
            else:
                # Unknown REHAB24 0/1/end conventions: guide frames are strictly
                # inside the overlap, never presented as repetition boundary GT.
                rep=next((r for r in correct_intervals if int(r['first_frame'])+1 <= index <= int(r['last_frame'])-2),None)
                if rep is None:continue
            sets=profiles[ex]['measurement_joint_sets']
            if profiles[ex]['visibility_policy']=='source_side':
                side='left' if rep and rep['source_subtype']=='left leg' else 'right' if rep and rep['source_subtype']=='right leg' else None
                chains=[sets[side]] if side else []
            else: chains=list(sets.values())
            if not any(valid[i,[JOINT_INDEX[n] for n in names]].all() for names in chains):continue
            mask=valid[i].copy();mask[:11]=False
            if mask.sum()<8:continue
            box=xy[i,mask];extent=box.max(axis=0)-box.min(axis=0)
            scale=float(extent.max())
            if scale<=1e-6:continue
            canonical=np.zeros((33,2),np.float32)
            canonical[mask]=(xy[i,mask]-(box.min(axis=0)+box.max(axis=0))/2)/scale
            score=int(mask.sum())
            data=dict(schema='ghost_reference_v1',exercise_id=ex,coordinate_space='reference_canvas_xy',
                      xy=canonical.tolist(),valid=mask.tolist(),reference_kind='static_source_pose_not_validated_start_position',
                      source_path=source['local_path'],source_sha256=source.get('sha256',meta.get('source_sha256')),
                      source_image_path=meta.get('source_image_path',source['local_path']),
                      source_image_sha256=meta.get('source_image_sha256',source.get('sha256',meta.get('source_sha256'))),
                      source_frame_0based=int(index),source_label='correct',
                      annotation_unit='video' if source['source_id']=='seven' else 'repetition',
                      source_partition='source_local_train_proposal_not_final_split',
                      pose_version=meta.get('pose_version'),not_training_ground_truth=True)
            candidates[ex].append((score,data))

    for directory in ['g5_pose_pilot','g5_quality_extension']:
        for path in sorted((ROOT/'data/interim'/directory).glob('*.npz')):
            with np.load(path,allow_pickle=False) as a:
                meta=json.loads(str(a['metadata_json']))
                if 'image_landmarks' in a:collect(meta,a['image_landmarks'],a['world_landmarks'],a['frame_indices'])
    model=ROOT/'models/pose_landmarker_full.task'
    videos=read('video_manifest.csv')
    for ex in ['E08','E09']:
        if candidates[ex]:continue
        rows=[r for r in videos if r['source_id']=='rehab24' and r['exercise_id']==ex
              and r['extra_person_flag']=='0' and r['local_path'] in train]
        for row in sorted(rows,key=lambda r:r['local_path'])[:4]:
            rep=next((r for r in reps if r['local_path']==row['local_path'] and r['form_label']=='correct' and r['interval_check']=='in_bounds'),None)
            if rep is None:continue
            first=int(rep['first_frame'])+1
            count=min(90,int(rep['last_frame'])-2-first+1)
            if count<=0:continue
            if digest(ROOT/row['local_path'])!=row['sha256']:raise ValueError('Source changed since audit')
            image,world,fps,size=extract_rgb(ROOT/row['local_path'],first,count,model)
            collect(dict(source=row,exercise_id=ex,decoded_image_width_height=size,
                         pose_version=importlib.metadata.version('mediapipe')),image,world,np.arange(first,first+count))
            if candidates[ex]:break
    arrays=[r for r in read('pose_array_manifest.csv') if r['exercise_id']=='E13' and r['coordinate_space']=='world_xyz' and r['local_path'] in train]
    for row in sorted(arrays,key=lambda r:r['local_path']):
        rep=next(r for r in reps if r['local_path']==row['local_path'] and r['form_label']=='correct' and r['interval_check']=='in_bounds')
        first=int(rep['first_frame'])+1;stop=min(int(rep['last_frame'])-1,first+90)
        world=np.load(ROOT/row['local_path'],mmap_mode='r',allow_pickle=False)[first:stop]
        image=np.load(ROOT/row['local_path'].replace('_3d.npy','_2d.npy'),mmap_mode='r',allow_pickle=False)[first:stop]
        image_path=row['local_path'].replace('_3d.npy','_2d.npy')
        collect(dict(source=row,exercise_id='E13',source_sha256=digest(ROOT/row['local_path']),
                     source_image_path=image_path,source_image_sha256=digest(ROOT/image_path),
                     pose_version='0.10.20_source_documented'),image,world,np.arange(first,stop),pixel_xy=True)
        if candidates['E13']:break
    missing=[ex for ex,items in candidates.items() if not items]
    if missing:raise ValueError('No trustworthy visible source reference for: '+','.join(missing))
    target=ROOT/'assets/ghosts';target.mkdir(parents=True,exist_ok=True)
    for ex,items in candidates.items():
        _,data=max(items,key=lambda item:item[0])
        (target/(ex+'.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
        profiles[ex]['ghost_asset']='assets/ghosts/'+ex+'.json'
        profiles[ex]['ghost_reference_status']='provisional_local_source_correct_static_guide'
    catalog_path.write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    report=ROOT/'results/ghost_references';report.mkdir(parents=True,exist_ok=True)
    (report/'manifest.json').write_text(json.dumps(dict(status='provisional_static_source_guides',
        assets={ex:dict(path='assets/ghosts/'+ex+'.json',sha256=digest(target/(ex+'.json'))) for ex in profiles},
        profile_sha256=digest(catalog_path)),indent=2),encoding='utf-8')
    print(json.dumps(dict(generated=len(candidates),exercise_ids=sorted(candidates),training_started=False)))


if __name__=='__main__':build()
