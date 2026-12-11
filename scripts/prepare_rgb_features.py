"""Catch up deterministic features from atomically completed RGB pose caches.

Reads all available source caches without fitting statistics or assigning train
labels. Uses its own writer lock; never acquires/changes the active RGB writer.
"""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,sys,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from extract_pose_cache import candidate_queue,extractor_spec,CACHE,atomic_json
from ai_fitness_coach.data.pose_cache import validate_cache,cache_key,sha256,cache_lock
from ai_fitness_coach.features.world import load_config,causal_resample
from ai_fitness_coach.features.batch import encode_sequence_batch


def run():
    settings=load_config();spec=extractor_spec(ROOT/'models/pose_landmarker_full.task');queue=candidate_queue()
    destination=ROOT/'data/interim/temporal_rgb_features';destination.mkdir(parents=True,exist_ok=True)
    records=[];pending=0;reused=0;created=0
    encoder_sha=sha256(ROOT/'src/ai_fitness_coach/features/world.py')
    batch_sha=sha256(ROOT/'src/ai_fitness_coach/features/batch.py')
    with cache_lock(destination):
        for row in queue:
            pose_key=cache_key(row['sha256'],spec);pose_path=CACHE/(pose_key+'.npz')
            if not pose_path.exists():pending+=1;continue
            validate_cache(pose_path,pose_key,row,spec)
            pose_sha=sha256(pose_path)
            signature=dict(schema='rgb_temporal_features_v1',pose_cache_key=pose_key,pose_cache_sha256=pose_sha,
                source_sha256=row['sha256'],pose_extractor=spec,settings=settings,encoder_sha256=encoder_sha,batch_sha256=batch_sha)
            key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
            target=destination/(key+'.npy');metadata_path=destination/(key+'.json')
            if target.exists() and metadata_path.exists():
                meta=json.loads(metadata_path.read_text())
                if meta['signature']!=signature or sha256(target)!=meta['feature_sha256']:raise ValueError('RGB feature cache provenance mismatch')
                x=np.load(target,mmap_mode='r',allow_pickle=False)
                if x.dtype!=np.float32 or x.shape!=(meta['feature_frames'],314) or not np.isfinite(x).all():raise ValueError('Invalid RGB features')
                reused+=1
            else:
                with np.load(pose_path,allow_pickle=False) as poses:
                    native=encode_sequence_batch(poses['world_landmarks'],poses['timestamps_s'],coordinate_space='world_xyz',
                        visibility=settings['visibility'],max_gap_s=settings['max_gap_s'])
                    x,_,_=causal_resample(native,poses['timestamps_s'],target_hz=settings['target_hz'],max_age_s=settings['max_resample_age_s'])
                temporary=target.with_suffix('.partial')
                with temporary.open('wb') as stream:np.save(stream,x,allow_pickle=False)
                temporary.replace(target)
                meta=dict(signature=signature,feature_sha256=sha256(target),feature_frames=len(x),
                          source_path=row['local_path'],source_id=row['source_id'],exercise_id=row['exercise_id'],
                          native_frames=int(row['frames']),training_split=None,training_labels_assigned=False)
                atomic_json(metadata_path,meta);created+=1
            records.append(dict(source_id=row['source_id'],exercise_id=row['exercise_id'],source_path=row['local_path'],
                feature_path=target.relative_to(ROOT).as_posix(),feature_sha256=meta['feature_sha256'],feature_frames=len(x),
                pose_cache_key=pose_key,pose_cache_sha256=pose_sha,source_sha256=row['sha256'],
                source_domain='current_rgb_full_world',training_approved=False))
            if len(records)%25==0:print('RGB FEATURES',len(records),'available completed sources',flush=True)
    report=dict(schema='rgb_temporal_feature_inventory_v1',status='deterministic_features_not_training_acceptance',
        candidate_videos=len(queue),prepared_videos=len(records),not_available_pose_caches=pending,
        created=created,reused=reused,feature_frames=sum(r['feature_frames'] for r in records),
        prepared_by_exercise=dict(Counter(r['exercise_id'] for r in records)),records=records,
        all_required_exercise_ids=[f'E{i:02d}' for i in range(1,14)],scaler_fitted=False,training_labels_assigned=False,
        final_split_approved=False,raw_rgb_sources_rehashed=False,
        source_integrity='Reads verified pose-cache provenance; raw RGB source SHA was checked by the pose extractor',
        includes_future_holdout_preprocessing_without_fit=True,
        limits=['Available-cache snapshot while extraction runs; not all 13 class features ready',
                'Source metadata copied for provenance only; no window/form labels or train assignments',
                'Deterministic RGB preprocessing may include future holdouts; no evaluation or fitted statistics',
                'REHAB26 pilot test arrays are not opened by this RGB-only utility'])
    out=ROOT/'results/temporal_rgb_features';(out/'runs').mkdir(parents=True,exist_ok=True)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    with (out/'runs'/(run_id+'.json')).open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2)
    atomic_json(out/'latest.json',report)
    print('COMPLETE',json.dumps({k:report[k] for k in ['prepared_videos','created','reused','not_available_pose_caches','prepared_by_exercise']}),flush=True)


if __name__=='__main__':run()
