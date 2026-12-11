"""One fixed TRAIN quantile fit per exercise; continuous validation, no activation."""
from collections import defaultdict
from datetime import datetime,timezone
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.counter_matrix import component_sequences,fit_ranges,replay_components
from ai_fitness_coach.analysis.motion_signals import MotionSignalExtractor
from ai_fitness_coach.data.pose_cache import sha256


def run():
    parent=ROOT/'results/current13_training/20261210T194145_d0a64d8d/index.json'
    index=json.loads(parent.read_text());records=index['recordings']
    if any(r['partition'] not in {'train','validation'} for r in records):raise ValueError('Closed test cannot enter count evaluation')
    catalog=json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises'];profiles={e['id']:e for e in catalog}
    extractor=MotionSignalExtractor(catalog);by_path=defaultdict(list)
    for b in index['bags']:by_path[b['feature_path']].append(b)
    out=ROOT/'results/all_counters';out.mkdir(parents=True,exist_ok=True)
    protocol=dict(schema='all13_count_protocol_v1',fit='TRAIN recording p10/p90 then equal-record median; no validation tuning',
        minimum_observed_samples=20,minimum_degree_span=3.,minimum_height_span=.05,baseline_fraction=.2,target_fraction=.8,
        reference_hz=20.,global_identity_verified=False,live_activation_allowed=False,test_arrays_opened=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    results={};parity=0
    for eid,profile in profiles.items():
        sequences=[]
        for r in records:
            if r['exercise_id']!=eid:continue
            p=ROOT/r['feature_path']
            if sha256(p)!=r['feature_sha256']:raise ValueError('Changed feature cache')
            raw=np.load(p,mmap_mode='r',allow_pickle=False)
            refs=by_path[r['feature_path']]
            subtypes={b.get('source_subtype','').lower().strip() for b in refs}
            sides={s for s in ['left','right'] if subtypes and all(s in text for text in subtypes)}
            side=next(iter(sides)) if len(sides)==1 else None
            comp,reason=component_sequences(raw,profile,active_side=side)
            # Independent point extractor parity at fixed samples; no video/test access.
            for i in np.linspace(0,len(raw)-1,min(3,len(raw)),dtype=int):
                pose=np.column_stack((raw[i,:99].reshape(33,3),raw[i,132:165]))
                for channel,signal in comp.items():
                    tracking=channel if channel in {'left','right'} and eid not in {'E03','E09','E10','E11','E13'} else None
                    direct=extractor.extract(eid,pose,coordinate_space='world_xyz',tracking_side=tracking,active_side=side)
                    source_channel='motion' if tracking else channel
                    observed=direct.channels.get(source_channel)
                    if observed is None or not signal['valid'][i] or not observed.valid:continue
                    key={'E01':'knee_angle_deg','E02':'elbow_angle_deg','E03':'elbow_angle_deg','E05':'elbow_angle_deg','E06':'elbow_angle_deg','E07':'trunk_lateral_abs_deg','E08':'elbow_angle_deg','E09':'knee_angle_deg','E10':'arm_abduction_deg','E11':'leg_abduction_deg','E13':'shoulder_extension_deg'}.get(eid)
                    for name,values in signal['values'].items():
                        actual=observed.values[key if name=='phase' else name]
                        if not np.isclose(values[i],actual,atol=1e-4):raise ValueError('Counter geometry parity mismatch '+eid)
                        parity+=1
            sequences.append(dict(partition=r['partition'],components=comp,record=r,reference_units=len(refs) if r['source_id']!='seven' else None,
                reference_semantics='published_rep_view_count' if r['source_id']=='rehab26' else 'conditional_source_annotation_count' if r['source_id']=='rehab24' else 'no_rep_count_ground_truth',
                source_side=side,reason=reason))
        ranges=fit_ranges([s for s in sequences if s['partition']=='train'],eid)
        replay=[]
        for seq in sequences:
            if seq['partition']!='validation':continue
            result=replay_components(seq['components'],ranges,single_side=profile['visibility_policy']=='single_reliable_side',compound=eid in {'E04','E12'})
            replay.append(dict(source_path=seq['record']['source_path'],source_id=seq['record']['source_id'],feature_sha256=seq['record']['feature_sha256'],
                source_side=seq['source_side'],reference_units=seq['reference_units'],reference_semantics=seq['reference_semantics'],**result))
        comparable=[r for r in replay if r['total'] is not None and r['reference_units'] is not None]
        errors=[r['total']-r['reference_units'] for r in comparable]
        results[eid]=dict(TRAIN_recordings=sum(s['partition']=='train' for s in sequences),validation_recordings=len(replay),ranges=ranges,
            comparison_recordings=len(comparable),validation_count_MAE=float(np.mean(np.abs(errors))) if errors else None,
            validation_count_RMSE=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            exact_count_fraction=float(np.mean(np.array(errors)==0)) if errors else None,
            not_comparable_recordings=len(replay)-len(comparable),records=replay,
            live_activation_allowed=False,form_decisions='all_unknown',
            acceptance='NOT_ACCEPTED_missing_GT_or_source_side_or_live_validation')
        print(eid,'validation',len(replay),'comparable',len(comparable),'MAE',results[eid]['validation_count_MAE'],flush=True)
    report=dict(schema='all13_counter_evaluation_v1',checked_at_utc=datetime.now(timezone.utc).isoformat(),protocol=protocol,
        index_path=str(parent.relative_to(ROOT)),index_sha256=sha256(parent),geometry_scalar_parity_checks=parity,results=results,
        test_arrays_opened=False,live_profiles_enabled=0,source_identity_independence_verified=False,
        limitations=['World-only normalized feature replay; image/framing/ready/person identity not certified',
        'Seven has video labels, no rep-count ground truth; no MAE invented',
        'REHAB24 source annotation counts are conditional; exact event boundaries unverified',
        'Active side is source metadata where unambiguous, not live inference',
        'No negative/rest benchmark or live form classification; all events unknown'])
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('COMPLETE all13; independent geometry checks',parity,flush=True)


if __name__=='__main__':run()
