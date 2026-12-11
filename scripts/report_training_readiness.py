"""13-movement metadata/feature join; report blockers without opening holdouts."""
import csv,json,sys,uuid
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.data.pose_cache import sha256,cache_lock


def read(name):
    with (ROOT/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def run():
    rgb=json.loads((ROOT/'results/temporal_rgb_features/latest.json').read_text())
    proposals=read('results/g6_group_review/source_local_proposals.csv')
    refs=read('results/g4_data_audit/repetition_view_manifest.csv')
    seven=read('results/g4_data_audit/seven_candidates.csv')
    videos=[r for r in read('results/g4_data_audit/video_manifest.csv') if r['source_id']=='rehab24']
    native=json.loads((ROOT/'results/temporal_preparation/latest.json').read_text())
    available={r['source_path']:r for r in rgb['records']};assignments={(r['source_id'],r['local_path']):r for r in proposals}
    rows=[]
    for exercise in CATALOG_IDS:
        for source,items in [('seven',seven),('rehab24',videos),('rehab26',native['recordings'])]:
            selected=[r for r in items if r['exercise_id']==exercise]
            if not selected:continue
            relevant=[r for r in refs if r['source_id']==source and r['exercise_id']==exercise]
            row=dict(exercise_id=exercise,source_id=source,source_assets=len(selected),training_validation_assets=0,
                prepared_training_validation_assets=0,missing_training_validation_features=0,
                label_unit='video' if source=='seven' else 'repetition',pending_interval_views=0,out_of_bounds_views=0)
            for r in selected:
                path=r.get('local_path',r.get('source_path'));a=assignments[(source,path)]
                if a['proposed_partition']=='test':continue
                row['training_validation_assets']+=1
                if source=='rehab26' or path in available:row['prepared_training_validation_assets']+=1
                else:row['missing_training_validation_features']+=1
            for r in relevant:
                if assignments[(source,r['local_path'])]['proposed_partition']=='test':continue
                row['pending_interval_views']+=r['frame_indexing']!='0_based_inclusive'
                row['out_of_bounds_views']+=r['interval_check']!='in_bounds'
            rows.append(row)
    seven_rows=[r for r in rows if r['source_id']=='seven']
    seven_ready=all(r['missing_training_validation_features']==0 for r in seven_rows) and len(seven_rows)==7
    rehab24_rows=[r for r in rows if r['source_id']=='rehab24']
    rehab24_ready=all(r['missing_training_validation_features']==0 for r in rehab24_rows) and len(rehab24_rows)==6
    try:
        with cache_lock(ROOT/'data/interim/rgb_pose_cache'):active=False
    except RuntimeError:active=True
    report=dict(schema='training_readiness_v1',checked_at_utc=datetime.now(timezone.utc).isoformat(),
        status='readiness_only_not_split_approval',required_exercise_ids=list(CATALOG_IDS),rows=rows,
        prepared_rgb_videos=rgb['prepared_videos'],raw_writer_active=active,seven_source_bag_features_ready=seven_ready,
        rehab24_video_recognition_features_ready=rehab24_ready,
        seven_missing_train_validation_features=sum(r['missing_training_validation_features'] for r in seven_rows),
        rehab26_source_bag_ready=True,full13_training_ready=False,opened_test_coordinate_arrays=0,
        blockers=['REHAB24/26 global participant alias verification remains unresolved',
            'REHAB24 source frame-index convention remains pending; out-of-bounds references remain quarantined',
            'Legacy REHAB26 world and current RGB pose domains require separate evaluation; no live-equivalence claim']
            +([] if seven_ready else ['Remaining Seven train/validation RGB features must be completed before source-seven training']),
        provenance_sha256={p:sha256(ROOT/p) for p in ['scripts/report_training_readiness.py','results/temporal_rgb_features/latest.json',
            'results/temporal_preparation/latest.json','results/g6_group_review/source_local_proposals.csv',
            'results/g4_data_audit/repetition_view_manifest.csv','results/g4_data_audit/seven_candidates.csv']},
        limits=['REHAB26 asset counts cover train/validation only; closed test not loaded',
                'RGB feature inventory may preprocess future holdouts without fitting or evaluating',
                'Source annotations do not establish per-window or per-frame form truth'])
    out=ROOT/'results/training_readiness';(out/'runs').mkdir(parents=True,exist_ok=True)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    text=json.dumps(report,indent=2);(out/'runs'/(run_id+'.json')).write_text(text)
    temp=out/'latest.partial';temp.write_text(text);temp.replace(out/'latest.json')
    with (out/'matrix.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:report[k] for k in ['prepared_rgb_videos','raw_writer_active','seven_source_bag_features_ready','seven_missing_train_validation_features','full13_training_ready']}))


if __name__=='__main__':run()
