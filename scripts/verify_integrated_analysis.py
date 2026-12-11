"""Check local evidence and activation gates without touching test images."""
import json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.data.pose_cache import sha256,cache_lock
from extract_pose_cache import extractor_spec


def run():
    def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
    posture=read('results/posture_geometry/latest.json');artifact=read('models/posture_geometry.json')
    smoke=read('results/integrated_analysis_smoke.json');gaps=read('results/arm_gaps/latest.json')
    checks={}
    project=read('results/v3_validation.json')
    checks['project_contracts']=project['passed'] and all(c['passed'] for c in project['checks'])
    log=(ROOT/'results/integrated_analysis_tests.log').read_text(encoding='utf-8-sig')
    count=re.search(r'Ran (\d+) tests',log)
    checks['automated_tests']=bool(count and int(count[1])>=116 and re.search(r'\nOK\s*$',log))
    checks['posture_provenance_current']=all(sha256(ROOT/path)==digest for path,digest in artifact['provenance_sha256'].items())
    checks['pose_bundle_matches']=sha256(ROOT/'models/pose_landmarker_full.task')==artifact['pose_spec']['model_sha256']
    checks['artifact_and_report_agree']=posture['artifact']==artifact
    checks['source_validation_gate']=artifact['source_validation_passed'] is True
    checks['no_person_independence_claim']=artifact['person_independence_verified'] is False and posture['final_split_approved'] is False
    records=posture['records'];groups={}
    for row in records:groups.setdefault(row['group_id'],set()).add(row['partition'])
    checks['posture_no_test_images']=posture['opened_test_images']==0 and all(r['partition'] in {'train','validation'} for r in records)
    checks['known_image_groups_kept']=all(len(parts)==1 for parts in groups.values())
    val=posture['validation'];cm=val['confusion_matrix'];correct=sum(cm[i][i] for i in range(3))
    checks['unknown_in_full_denominator']=sum(sum(row) for row in cm)==val['samples'] and val['accuracy_all']==correct/val['samples']
    registry=read('configs/counters.json')['profiles']
    checks['all_13_real_counters_disabled']=len(registry)==13 and all(not p['enabled'] and p['thresholds'] is None for p in registry.values())
    checks['arm_test_closed']=all(v['opened_test_arrays']==0 and not v['test_evaluation_performed'] for v in gaps['results'].values())
    checks['grace_not_promoted']=all(v['recommendation']=='retain_no_grace' for v in gaps['results'].values())
    manual=smoke['manual_real_video']
    checks['real_video_worker_ui']=not manual['errors'] and manual['worker_processed_frames']>=50 and manual['analysis_runs_on_every_processed_frame'] and not manual['last_counter']['available']
    still=smoke['posture_still_replay']
    checks['posture_time_conservation']=abs(sum(still['final']['durations'].values())-(still['frames']-1)/30)<1e-8
    checks['still_demo_honestly_labeled']=still['clock']=='simulated_30Hz' and smoke['real_camera_test_performed'] is False
    active=read('results/g6_pose_extraction/latest.json')
    checks['protected_extractor_unchanged']=extractor_spec(ROOT/'models/pose_landmarker_full.task')==active['extractor']
    try:
        with cache_lock(ROOT/'data/interim/rgb_pose_cache'):writer_active=False
    except RuntimeError:writer_active=True
    inventory=read('results/g6_pose_extraction/inventory.json')
    checks['g6_running_or_completed']=writer_active or inventory['completed_videos']==inventory['candidate_videos']
    report=dict(passed=all(checks.values()),checks=checks,automated_test_count=int(count[1]) if count else None,
                g6_writer_active=writer_active,g6_inventory_snapshot=inventory,
                source_images_rehashed_in_this_verification=False,
                source_integrity_note='Calibration rehashes every selected train/validation source image; verification checks reports/code/model only',
                scope='Source-local experimental geometry and integration evidence, not final person-independent product acceptance')
    (ROOT/'results/integrated_analysis_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=report['passed'],checks=checks,automated_test_count=report['automated_test_count'])),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(run())
