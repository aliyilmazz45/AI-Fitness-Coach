"""Replay TRAIN-only form diagnosis without fitting or reading validation arrays."""
import argparse,csv,json,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.repetition_core import validate_core_index
from ai_fitness_coach.features.quality import JOINT_INDEX
from ai_fitness_coach.inference.repetition_core import RepetitionCoreCheckpoint
from ai_fitness_coach.data.rehab24_diagnostics import form_errors,camera_orientation,first_source_pairs
from train_temporal_bags import Bags,collate


def read(path,delimiter=','):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream,delimiter=delimiter))


def verify(path):
    summary=json.loads(path.read_text());out=path.parent;config=summary['settings'];parent=json.loads((ROOT/config['parent_summary']).read_text());index=json.loads((ROOT/parent['index_path']).read_text());validate_core_index(index)
    checks={}
    def check(name,ok):
        checks[name]=bool(ok)
        if not ok:raise ValueError('Failed '+name)
    check('frozen_inputs',all(sha256(ROOT/p)==h for p,h in summary['input_sha256'].items()))
    check('diagnostic_code',all(sha256(ROOT/p)==h for p,h in summary['provenance_sha256'].items()))
    check('parent_model_code',all(sha256(ROOT/p)==h for p,h in parent['provenance_sha256'].items()))
    check('no_fit_val_test_runtime',summary['new_model_fits']==0 and summary['validation_coordinate_arrays_opened']==0
          and summary['test_coordinate_arrays_opened']==0 and summary['runtime_activation_allowed'] is False)
    train=[dict(b) for b in index['bags'] if b['partition']=='train'];train_records={r['feature_path']:r for r in index['recordings'] if r['partition']=='train'}
    check('train_coordinate_inventory',set(summary['feature_sha256'])==set(train_records) and len(train_records)==86)
    labels={(r['video_id'],int(r['first_frame']),int(r['last_frame'])):r for r in read(ROOT/'data/raw/rehab24/metadata/Segmentation.csv',';')}
    profiles={p['id']:p for p in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
    arrays={}
    for p,r in train_records.items():
        check('train_feature_'+str(len(arrays)),sha256(ROOT/p)==summary['feature_sha256'][p])
        arrays[p]=np.load(ROOT/p,mmap_mode='r',allow_pickle=False)
    check('train_pose_hashes',all(sha256(ROOT/p)==h for p,h in summary['native_pose_sha256'].items()))
    observations=json.loads((out/'observations.json').read_text());predictions=read(out/'train_predictions.csv');lookup={b['bag_id']:b for b in train}
    check('all_train_references_retained',set(observations)==set(lookup) and len(observations)==1448)
    for b in train:
        raw=labels[(b['capture_group_id'].split(':',1)[1],b['source_first_frame'],b['source_last_frame'])]
        b['source_orientation']=raw['cam17_orientation'];o=observations[b['bag_id']]
        if b['form_target']!=1-int(raw['correctness']) or o['camera_orientation']!=camera_orientation(raw['cam17_orientation'],b['source_camera_view']):
            raise ValueError('Changed source label/view')
        x=arrays[b['feature_path']];valid=(x[:,132:165]>.5)&(x[:,313:314]>.5)
        scores=[];names=[]
        for w in b['windows']:
            a,z=w['window_start'],w['window_stop'];chains=profiles[b['exercise_id']]['measurement_joint_sets']
            fractions={name:float(valid[a:z][:,[JOINT_INDEX[j] for j in joints]].all(1).mean()) for name,joints in chains.items()}
            name=max(fractions,key=fractions.get);names.append(name);scores.append(fractions[name])
        scores=np.asarray(scores);eligible=int((scores>=config['minimum_same_chain_fraction']).sum())
        if (o['windows']!=len(scores) or o['eligible_windows']!=eligible or o['has_eligible_window']!=bool(eligible)
                or o['selected_chain_counts']!=dict(Counter(names))
                or o['mean_same_chain_fraction']!=(float(scores.mean()) if len(scores) else None)):
            raise ValueError('Independent observation replay differs')
        side={'left leg':'left','right leg':'right','front leg left':'left','front leg right':'right'}.get(b['source_subtype'])
        if b['exercise_id'] in {'E09','E11'} and side is not None:
            joints=[JOINT_INDEX[side+'_'+j] for j in ['shoulder','hip','knee','ankle']]
            side_eligible=sum(valid[w['window_start']:w['window_stop']][:,joints].all(1).mean()>=config['minimum_same_chain_fraction'] for w in b['windows'])
            if o['annotated_side_eligible_windows']!=side_eligible:raise ValueError('Annotated side replay differs')
    check('all_1448_observations_and_sides_replayed',True)
    check('train_csv_source_labels',all(int(r['truth_form'])==lookup[r['bag_id']]['form_target']
          and int(r['truth_exercise'])==lookup[r['bag_id']]['class_index']
          and r['subject_id']==lookup[r['bag_id']]['subject_id']
          and r['has_eligible_window']==str(observations[r['bag_id']]['has_eligible_window']) for r in predictions))
    for cell in summary['visibility_cells']:
        rows=[o for o in observations.values() if o['exercise_id']==cell['exercise_id'] and o['camera_orientation']==cell['camera_orientation']]
        if (cell['references']!=len(rows) or cell['eligible_windows']!=sum(o['eligible_windows'] for o in rows)
                or cell['views_with_form_evidence']!=sum(o['has_eligible_window'] for o in rows)
                or cell['annotated_side_views_with_evidence']!=sum(o['annotated_side_has_evidence'] is True for o in rows)):
            raise ValueError('Visibility cell differs')
    check('visibility_cells',True)
    torch.set_num_threads(2)
    for arch,result in parent['results'].items():
        loaded=RepetitionCoreCheckpoint(ROOT/result['checkpoint'],allow_research=True)
        scaled={p:loaded.scaler.transform(x) for p,x in arrays.items()};loader=DataLoader(Bags(train,scaled,index['settings']),batch_size=32,collate_fn=collate)
        replay={}
        with torch.inference_mode():
            for x,owners,y,f,ids in loader:
                logits,form=loaded.model.forward_bags(x,owners,len(y),y,chunk_size=128)
                for i,key in enumerate(ids):replay[key]=(int(logits[i].argmax()),int(form[i].argmax()))
        rows=[r for r in predictions if r['architecture']==arch]
        check(arch+'_all_train_predictions',len(rows)==1448 and {r['bag_id'] for r in rows}==set(lookup)
              and all((int(r['predicted_exercise']),int(r['predicted_form']))==replay.get(r['bag_id'],(13,2)) for r in rows))
        check(arch+'_train_metrics',form_errors(rows,'predicted_form')==summary['train_metrics'][arch])
    frozen=read(ROOT/Path(config['parent_summary']).parent/'validation_predictions.csv')
    val_refs={b['bag_id']:b for b in index['bags'] if b['partition']=='validation'}
    validation=[]
    for row in frozen:
        b=val_refs[row['bag_id']];raw=labels[(b['capture_group_id'].split(':',1)[1],b['source_first_frame'],b['source_last_frame'])]
        validation.append(dict(row,partition='validation',exercise_id=b['exercise_id'],subject_id=b['subject_id'],
                               camera_orientation=camera_orientation(raw['cam17_orientation'],b['source_camera_view']),
                               source_subtype=b['source_subtype'],extra_person_flag=str(b['source_extra_person_flag']),
                               predicted_form=row['predicted_manual_form']))
    all_rows=predictions+validation;cells=read(out/'error_cells.csv')
    for cell in cells:
        rows=[r for r in all_rows if r['partition']==cell['partition'] and r['architecture']==cell['architecture'] and r['exercise_id']==cell['exercise_id']]
        if cell['group']!='all':
            key,value=cell['group'].split(':',1)
            if key=='has_form_evidence':key='has_eligible_window'
            rows=[r for r in rows if str(r[key])==value]
        expected=form_errors(rows,'predicted_form')
        if any(str(v)!=cell[k] for k,v in expected.items()):raise ValueError('Error cell replay differs')
    check('all_error_cells',True)
    by_id={b['bag_id']:b for b in train}
    for visual,(exercise,camera) in zip(summary['visual_review'],config['visual_cells']):
        pair=first_source_pairs(train,exercise,camera)
        if [b['bag_id'] for b in pair]!=[r['bag_id'] for r in visual['records']]:raise ValueError('Fixed source visual selection changed')
        for rec in visual['records']:
            b=by_id[rec['bag_id']]
            if rec['partition']!='train' or sha256(ROOT/rec['source_path'])!=rec['source_sha256']:raise ValueError('Visual source changed')
            for shot in rec['frames']:
                expected=b['core']['core_start']+int(round((b['core']['core_stop']-b['core']['core_start']-1)*shot['fraction']))
                if shot['frame_index']!=expected:raise ValueError('Visual sample outside requested core')
    check('four_fixed_train_visual_pairs',len(summary['visual_review'])==4 and not summary['unavailable_visual_cells'])
    check('registry_unchanged',sha256(ROOT/'results/source_model_registry.json')==summary['source_registry_sha256'])
    result=dict(passed=all(checks.values()),checks=checks,training_recordings_replayed=86,training_references_replayed=1448,
                selected_checkpoint_replays=2,error_cells_replayed=len(cells),validation_arrays_opened=0,test_arrays_opened=0,new_model_fits=0,
                verifier_sha256=sha256(Path(__file__)),summary_sha256=sha256(path))
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);args=parser.parse_args();verify(args.summary)
