"""Train-proposal-only component QA, not threshold fitting or rep evaluation."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.analysis.motion_signals import MotionSignalExtractor,SCHEMA
from pilot_pose_features import extract_rgb,digest


def read(name):
    with (ROOT/'results/g4_data_audit'/name).open(encoding='utf-8',newline='') as h:return list(csv.DictReader(h))


def run():
    profiles=json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']
    extractor=MotionSignalExtractor(profiles)
    with (ROOT/'results/g6_group_review/source_local_proposals.csv').open(encoding='utf-8',newline='') as h:
        train={r['local_path'] for r in csv.DictReader(h) if r['proposed_partition']=='train'}
    reps=read('repetition_view_manifest.csv')
    videos={r['local_path']:r for r in read('video_manifest.csv')}
    arrays={r['local_path']:r for r in read('pose_array_manifest.csv')}
    target=ROOT/'data/interim/motion_signal_inputs';target.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for profile in profiles:
        ex=profile['id'];guide=json.loads((ROOT/profile['ghost_asset']).read_text())
        source=guide['source_path'];frame=guide['source_frame_0based']
        if source not in train:raise ValueError('Diagnostic source is not in the provisional train proposal')
        if digest(ROOT/source)!=guide['source_sha256']:raise ValueError('Reference source changed')
        selected=None
        candidates=[target/(ex+'.npz')]
        for folder in ['g5_pose_pilot','g5_quality_extension']:
            candidates+=sorted((ROOT/'data/interim'/folder).glob('*.npz'))
        for path in candidates:
            if not path.exists():continue
            with np.load(path,allow_pickle=False) as data:
                meta=json.loads(str(data['metadata_json']))
                if (meta['source']['local_path']==source and 'image_landmarks' in data
                        and frame in data['frame_indices']):
                    selected=(data['world_landmarks'].copy(),data['image_landmarks'].copy(),data['frame_indices'].copy(),meta)
                    break
        input_kind='reused_short_pose_qa'
        if selected is None:
            if source in arrays:
                first=max(0,frame-30);stop=min(int(arrays[source]['frames']),first+90)
                world=np.array(np.load(ROOT/source,mmap_mode='r',allow_pickle=False)[first:stop],dtype=np.float32)
                image=None;indices=np.arange(first,stop)
                meta=dict(source=arrays[source],exercise_id=ex,coordinate_space='world_xyz',source_sha256=guide['source_sha256'],purpose='component_qa_only')
                input_kind='legacy_world_snippet'
            else:
                row=videos[source];first=max(0,frame-30);count=min(90,int(row['frames'])-first)
                image,world,fps,size=extract_rgb(ROOT/source,first,count,ROOT/'models/pose_landmarker_full.task')
                indices=np.arange(first,first+count)
                meta=dict(source=row,exercise_id=ex,decoded_image_width_height=size,coordinate_space='world_xyz',
                          source_sha256=guide['source_sha256'],purpose='component_qa_only',training_labels_assigned=False)
                input_kind='new_bounded_rgb_snippet'
            payload=dict(world_landmarks=world,frame_indices=indices,metadata_json=np.array(json.dumps(meta)))
            if image is not None:payload['image_landmarks']=image
            np.savez_compressed(target/(ex+'.npz'),**payload)
        else:world,image,indices,meta=selected
        side=None
        if profile['visibility_policy']=='single_reliable_side':
            scores={s:sum(extractor.extract(ex,p,coordinate_space='world_xyz',image=image[i] if image is not None else None,tracking_side=s).valid for i,p in enumerate(world)) for s in ['left','right']}
            side=max(scores,key=scores.get)
        components=defaultdict(list);reasons=Counter();valid_frames=0
        for i,p in enumerate(world):
            active=None
            if ex in {'E09','E11'}:
                subtypes={r['source_subtype'] for r in reps if r['local_path']==source and r['interval_check']=='in_bounds'
                          and int(r['first_frame'])+1<=indices[i]<=int(r['last_frame'])-2}
                mapping={'left leg':'left','right leg':'right','front leg left':'left','front leg right':'right'}
                if len(subtypes)==1:active=mapping.get(next(iter(subtypes)))
            result=extractor.extract(ex,p,coordinate_space='world_xyz',image=image[i] if image is not None else None,
                                     tracking_side=side,active_side=active)
            valid_frames+=result.valid
            if not result.valid:
                reasons[result.reason]+=1
                for s in result.channels.values():
                    if not s.valid:reasons[s.reason]+=1
            for channel,s in result.channels.items():
                if s.valid:
                    for name,value in s.values.items():components[(channel,name,s.units[name])].append(value)
        ranges=[]
        for (channel,name,unit),values in components.items():
            ranges.append(dict(channel=channel,component=name,unit=unit,samples=len(values),
                               minimum=float(np.min(values)),median=float(np.median(values)),maximum=float(np.max(values))))
        entry=dict(exercise_id=ex,source_path=source,source_sha256=guide['source_sha256'],
                   source_partition='source_local_train_proposal',input_kind=input_kind,frames=len(world),
                   valid_frames=valid_frames,image_bounds_checked=image is not None,tracking_side=side,
                   tracking_side_selection='fixed best-coverage snippet diagnostic, not online inference' if side else None,
                   active_side_source='source subtype inside conservative interval core' if ex in {'E09','E11'} else 'source/profile',
                   unmeasurable_reasons=dict(reasons),components=ranges)
        summaries.append(entry);print(ex,valid_frames,'/',len(world),flush=True)
    view_checks=[]
    def compare_view(ex,source,world,image,view,physical_rep=None):
        if source not in train:raise ValueError('Supplemental view is outside train proposal')
        options=['left','right'] if ex=='E06' else [None]
        observations=[]
        for side in options:
            values=[]
            for i,p in enumerate(world):
                frame=extractor.extract(ex,p,coordinate_space='world_xyz',image=image[i] if image is not None else None,tracking_side=side)
                if frame.valid:
                    channel=next(iter(frame.channels.values()))
                    values.append(channel.values['elbow_angle_deg' if ex=='E06' else 'shoulder_extension_deg'])
            observations.append((side,values))
        side,values=max(observations,key=lambda pair:len(pair[1]))
        view_checks.append(dict(exercise_id=ex,source_path=source,source_sha256=digest(ROOT/source),view=view,
                                frames=len(world),valid_frames=len(values),fixed_diagnostic_side=side,
                                component='elbow_angle_deg' if ex=='E06' else 'shoulder_extension_deg',
                                minimum=min(values) if values else None,maximum=max(values) if values else None,
                                synchronized_rep_id=physical_rep))
    for path in sorted((ROOT/'data/interim/g5_quality_extension').glob('*_E06_*.npz')):
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata_json']));source=meta['source']['local_path']
            if source in train:compare_view('E06',source,data['world_landmarks'],data['image_landmarks'],meta['source']['camera_view'])
    guide=json.loads((ROOT/'assets/ghosts/E13.json').read_text())
    source=guide['source_path']
    for camera in ['cam1','cam2','cam3']:
        related=source.replace('cam1',camera)
        rep=next(r for r in reps if r['local_path']==related and r['form_label']=='correct' and r['interval_check']=='in_bounds')
        first,stop=int(rep['first_frame'])+1,int(rep['last_frame'])
        world=np.load(ROOT/related,mmap_mode='r',allow_pickle=False)[first:stop]
        compare_view('E13',related,world,None,rep['relative_camera_angle_deg'],rep['physical_rep_id'])
    report=dict(schema=SCHEMA,status='component_qa_not_calibration',samples=summaries,view_sensitivity_checks=view_checks,
                profile_sha256=digest(ROOT/'configs/exercises.json'),thresholds_fitted=False,live_counters_enabled=False,
                limitations=['Selected source-correct reference neighborhoods, not representative holdout performance',
                             'Source-local train proposal is not final global person-independent approval',
                             'No repetitions/form accuracy or clinical angle ground truth evaluated',
                             'World depth and body axes are monocular estimates; phase sign/plane still need source validation'])
    output=ROOT/'results/motion_signals';output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(dict(exercises=len(summaries),frames=sum(s['frames'] for s in summaries),valid=sum(s['valid_frames'] for s in summaries))))


if __name__=='__main__':run()
