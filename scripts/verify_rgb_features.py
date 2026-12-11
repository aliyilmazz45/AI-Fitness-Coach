"""Real RGB feature-prefix parity and raw-writer protection evidence."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.features.world import encode_sequence,causal_resample,load_config
from ai_fitness_coach.data.pose_cache import sha256,cache_lock
from extract_pose_cache import extractor_spec


def run():
    report=json.loads((ROOT/'results/temporal_rgb_features/latest.json').read_text())
    settings=load_config();checks={};errors={}
    checks['no_fitting_or_label_assignment']=not report['scaler_fitted'] and not report['training_labels_assigned'] and not report['final_split_approved']
    checks['all_records_unapproved']=all(not r['training_approved'] for r in report['records'])
    checks['reuse_verified']=report['reused']>0
    for source in ['seven','rehab24']:
        row=next(r for r in report['records'] if r['source_id']==source)
        feature_path=ROOT/row['feature_path'];pose_path=ROOT/'data/interim/rgb_pose_cache'/(row['pose_cache_key']+'.npz')
        checks[source+'_feature_hash']=sha256(feature_path)==row['feature_sha256']
        checks[source+'_pose_cache_hash']=sha256(pose_path)==row['pose_cache_sha256']
        with np.load(pose_path,allow_pickle=False) as pose:
            world=pose['world_landmarks'][:180];times=pose['timestamps_s'][:180]
        expected=encode_sequence(world,times,coordinate_space='world_xyz',visibility=settings['visibility'],max_gap_s=settings['max_gap_s'])
        expected,_,_=causal_resample(expected,times,target_hz=settings['target_hz'],max_age_s=settings['max_resample_age_s'])
        actual=np.load(feature_path,mmap_mode='r',allow_pickle=False)[:len(expected)]
        checks[source+'_live_encoder_prefix_parity']=bool(np.allclose(actual,expected,rtol=5e-5,atol=2e-5))
        errors[source]=float(np.max(np.abs(actual-expected)))
    latest=json.loads((ROOT/'results/g6_pose_extraction/latest.json').read_text())
    checks['protected_raw_extractor_unchanged']=latest['extractor']==extractor_spec(ROOT/'models/pose_landmarker_full.task')
    try:
        with cache_lock(ROOT/'data/interim/rgb_pose_cache'):active=False
    except RuntimeError:active=True
    completed=(latest.get('status')=='completed_selected_batch_not_full_corpus'
        and latest.get('completed_videos_in_batch')==report['candidate_videos']
        and len(latest.get('entries',[]))==report['candidate_videos']
        and all(e['status'] in {'extracted','reused'} for e in latest['entries']))
    checks['raw_writer_active_or_full_queue_completed']=active or completed
    result=dict(passed=all(checks.values()),checks=checks,max_abs_prefix_error=errors,
        validated_prefix_native_frames_per_source=180,prepared_videos=report['prepared_videos'],raw_writer_active=active,full_raw_queue_completed=completed,
        scope='Two real source-prefix parity checks plus cache/writer guards, not full 13 training or anatomical validation')
    (ROOT/'results/temporal_rgb_features/verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(run())
