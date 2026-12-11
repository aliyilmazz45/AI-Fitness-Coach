"""Prepare the source-local REHAB26 learning pilot while RGB extraction runs."""
import argparse,csv,json,sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import uuid

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.features.batch import encode_sequence_batch
from ai_fitness_coach.features.world import causal_resample,load_config
from ai_fitness_coach.data.training import validate_source_roles,repetition_windows,validate_training_index,CATALOG_IDS,PILOT_IDS
from ai_fitness_coach.data.groups import require_approved_split
from ai_fitness_coach.data.pose_cache import sha256,cache_lock


def prepare():
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',choices=['rehab26_pilot','full_13'],default='rehab26_pilot')
    parser.add_argument('--approval',type=Path);args=parser.parse_args()
    if args.protocol=='full_13':
        approval=json.loads(args.approval.read_text(encoding='utf-8')) if args.approval else {}
        require_approved_split(approval)
        raise ValueError('Full-13 assembly also requires verified RGB/REHAB24 intervals; source pilot cannot substitute for it')
    def read(path):return list(csv.DictReader((ROOT/path).open(encoding='utf-8',newline='')))
    settings=json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8'));features=load_config()
    proposals={r['local_path']:r for r in read('results/g6_group_review/source_local_proposals.csv') if r['source_id']=='rehab26'}
    arrays=[r for r in read('results/g4_data_audit/pose_array_manifest.csv') if r['coordinate_space']=='world_xyz' and r['source_id']=='rehab26']
    rows=[dict(r,proposed_partition=proposals[r['local_path']]['proposed_partition']) for r in arrays]
    roles=validate_source_roles(rows)
    if Counter(roles.values())!=Counter(train=3,validation=1,test=1):raise ValueError('Expected 3/1/1 source participants')
    refs=read('results/g4_data_audit/repetition_view_manifest.csv')
    paths=['scripts/prepare_temporal_training.py','configs/training.json','configs/features.json','src/ai_fitness_coach/features/batch.py',
           'src/ai_fitness_coach/features/world.py','src/ai_fitness_coach/data/training.py',
           'results/g6_group_review/source_local_proposals.csv','results/g4_data_audit/pose_array_manifest.csv',
           'results/g4_data_audit/repetition_view_manifest.csv']
    provenance={p:sha256(ROOT/p) for p in paths}
    signature=dict(feature_schema=features['schema'],encoder_sha256=provenance['src/ai_fitness_coach/features/world.py'],
        batch_sha256=provenance['src/ai_fitness_coach/features/batch.py'],features=features,
        source_domain='rehab26_legacy_estimated_world',native_fps=30.)
    cache=ROOT/'data/interim/temporal_features';cache.mkdir(parents=True,exist_ok=True)
    windows=[];recordings=[];reference_views=[];excluded=Counter();reused=0
    import hashlib
    with cache_lock(cache):
        for row in rows:
            if row['proposed_partition']=='test':continue  # Never open test coordinates.
            source=ROOT/row['local_path'];source_hash=sha256(source)
            key=hashlib.sha256(json.dumps(dict(source_sha256=source_hash,**signature),sort_keys=True).encode()).hexdigest()
            target=cache/(key+'.npy');meta_path=cache/(key+'.json')
            if target.exists() and meta_path.exists():
                meta=json.loads(meta_path.read_text())
                if meta['source_sha256']!=source_hash or sha256(target)!=meta['feature_sha256']:raise ValueError('Feature cache provenance mismatch')
                values=np.load(target,mmap_mode='r',allow_pickle=False);times=np.arange(len(values))/settings['target_hz']
                if values.shape[1:]!=(314,) or values.dtype!=np.float32 or not np.isfinite(values).all():raise ValueError('Invalid cached features')
                reused+=1
            else:
                world=np.load(source,mmap_mode='r',allow_pickle=False)
                if world.shape!=(int(row['frames']),33,4):raise ValueError('Unexpected source shape')
                native_times=np.arange(len(world))/30.
                native=encode_sequence_batch(world,native_times,coordinate_space='world_xyz',
                    visibility=features['visibility'],max_gap_s=features['max_gap_s'])
                values,times,_=causal_resample(native,native_times,target_hz=settings['target_hz'],max_age_s=features['max_resample_age_s'])
                partial=target.with_suffix('.partial')
                with partial.open('wb') as stream:np.save(stream,values,allow_pickle=False)
                partial.replace(target)
                meta=dict(source_sha256=source_hash,signature=signature,feature_sha256=sha256(target),
                          frames=len(values),shape=list(values.shape),source_frames=len(world))
                temporary=meta_path.with_suffix('.partial');temporary.write_text(json.dumps(meta,indent=2));temporary.replace(meta_path)
                del native,world
            relevant=[r for r in refs if r['source_id']=='rehab26' and r['local_path']==row['local_path']]
            built,skipped=repetition_windows(values,times,relevant,settings);excluded.update(skipped)
            common=dict(source_id='rehab26',source_path=row['local_path'],source_sha256=source_hash,
                        feature_path=target.relative_to(ROOT).as_posix(),feature_sha256=meta['feature_sha256'],
                        subject_id=row['subject_id'],capture_group_id=row['capture_group_id'],
                        partition=row['proposed_partition'],exercise_id=row['exercise_id'],class_index=CATALOG_IDS.index(row['exercise_id']))
            windows.extend(dict(common,**w) for w in built)
            reference_views.extend(dict(common,physical_rep_id=r['physical_rep_id'],
                form_target={'correct':0,'incorrect':1}.get(r['form_label'],-1)) for r in relevant
                if r['interval_check']=='in_bounds' and r['frame_indexing']=='0_based_inclusive')
            recordings.append(dict(common,frames=len(values),windows=len(built)))
            print('FEATURES',len(recordings),'/36',row['exercise_id'],row['proposed_partition'],len(values),'frames',len(built),'windows',flush=True)
    index=dict(schema='temporal_window_index_v1',protocol=args.protocol,
        status='source_local_pilot_not_full_13_acceptance',class_schema_version=3,catalog_ids=list(CATALOG_IDS),supported_exercise_ids=list(PILOT_IDS),
        settings=settings,feature_config=features,subject_roles=roles,recordings=recordings,windows=windows,reference_views=reference_views,
        excluded=dict(excluded),reused_feature_files=reused,opened_test_arrays=0,final_split_approved=False,
        provenance_sha256=provenance,source_domain=signature['source_domain'],
        limits=['Only E01/E10/E13 source-local learning pilot; all 13 remain mandatory',
                'One validation participant, synchronized views and overlapping windows are correlated',
                'No test coordinates opened; no RGB/live domain equivalence or form-error localization claim',
                'Window boundaries contained in source repetitions; counts are not independent physical repetitions'])
    validate_training_index(index,args.protocol)
    out=ROOT/'results/temporal_preparation';(out/'runs').mkdir(parents=True,exist_ok=True)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    data=json.dumps(index,indent=2)
    with (out/'runs'/(run_id+'.json')).open('x',encoding='utf-8') as f:f.write(data)
    temporary=out/'latest.partial';temporary.write_text(data,encoding='utf-8');temporary.replace(out/'latest.json')
    print('COMPLETE',json.dumps(dict(recordings=len(recordings),windows=len(windows),excluded=dict(excluded),
                                   counts=dict(Counter(f"{w['partition']}:{w['exercise_id']}" for w in windows)))),flush=True)


if __name__=='__main__':prepare()
