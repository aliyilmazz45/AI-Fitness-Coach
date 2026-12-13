"""Validate V3 contracts and metadata, not model/UI/camera behavior."""
import csv,hashlib,json,re,shutil,subprocess
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAMES=['Bodyweight Squat','Push-up','Alternating Dumbbell Biceps Curl','Dumbbell Shoulder Press','Bent-over Dumbbell Row','Overhead Triceps Extension','Dumbbell Side Bend','Incline Push-up','Stationary Lunge','Standing Arm Abduction','Standing Leg Abduction','Arm V-W','Standing Shoulder Extension']
def load(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def file_checksum(path,algorithm):
    digest=hashlib.new(algorithm);size=0
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            size+=len(block);digest.update(block)
    return size,digest.hexdigest()
def has_obsolete_scope(text):
    # A measured 20/20 repetition count is not a twenty-exercise scope claim.
    return bool(re.search(r'20\s+(?:hareket|egzersiz|sınıf)|20/20(?=\s*(?:hareket|egzersiz|sınıf|kabul))|\bH20\b|\bplank\b',text,re.I))
def validate():
    checks=[]
    def check(name,ok,detail=''):checks.append(dict(name=name,passed=bool(ok),detail=detail))
    docs=['PROJECT','MEMORY','PROGRESS','PLAN','DECISIONS','DATASETS','ARCHITECTURE','EXPERIMENTS','TEST_PLAN','ISSUES','CHANGELOG','SOURCE_CHECK','INITIAL_ANALYSIS','ENVIRONMENT','TECHNOLOGY_REVIEW','SCOPE_CHANGE_V3','DOWNLOAD_PLAN','DATA_PIPELINE']
    check('required_documents',all((ROOT/f'docs/{n}.md').is_file() for n in docs))
    catalog=load('configs/exercises.json'); ex=catalog['exercises']; ids=[f'E{i:02}' for i in range(1,14)]
    check('13_names_order',[e['name'] for e in ex]==NAMES)
    check('schema3_class_order',catalog['schema_version']==3 and catalog['num_exercise_classes']==13 and [e['id'] for e in ex]==ids and [e['class_index'] for e in ex]==list(range(13)))
    check('all13_required_repetitions',all(e['required'] and e['counter_kind']=='repetitions' for e in ex))
    check('source_ghosts_only',all(e['ghost_source']=='existing_correct_dataset_sequence' for e in ex))
    check('joint_angle_phase_profiles',all(e['required_landmarks'] and e['recommended_views'] and len(e['phase_sequence'])>=3 and e['initial_position'] for e in ex))
    sources={d['id'] for d in load('configs/datasets.json')['datasets']}
    check('only_four_sources',sources=={'seven','rehab24','rehab26','sitting'})
    check('source_references',all(set(e['candidate_dataset_ids'])<=sources-{'sitting'} for e in ex))
    rt=load('configs/runtime.json')
    product=load('configs/product.json')
    check('d82_count_only_scope',product['exercise_ids']==ids and product['form_assessment_enabled'] is False
          and product['error_explanations_enabled'] is False and product['posture_in_active_ui'] is False)
    check('d82_automatic_with_manual_fallback',product['default_mode']=='automatic' and product['manual_fallback'] is True)
    tuning=load('configs/counter_tuning.json') if (ROOT/'configs/counter_tuning.json').exists() else {}
    check('d83_separate_manual_automatic_tuning',all(set(tuning.get(key,{}))<=set(ids) for key in ('manual_overrides','exercise_overrides'))
          and all(set(v)<= {'amplitude_scale','smoothing_tau_s'} for key in ('manual_overrides','exercise_overrides') for v in tuning.get(key,{}).values()))
    check('runtime13_no_training_capture',rt['num_exercise_classes']==13 and rt['class_schema_version']==3 and rt['training_data_collection_allowed'] is False and rt['local_camera_test_allowed'] is True and rt['record_video_by_default'] is False)
    p=load('configs/posture.json')
    check('posture_time_not_reps',p['mode']=='POSTURE' and p['count_repetitions'] is False and set(p['source_labels'])=={'goodposture','forwardbadposture','backwardbadposture'} and set(p['untrained_runtime_states'])=={'no_person','unmeasurable'})
    check('no_fabricated_calibration',all(e['thresholds'] is None and e['profile_status']=='design_not_calibrated' for e in ex))
    with (ROOT/'tests/test_cases.csv').open(encoding='utf-8',newline='') as f:cases=list(csv.DictReader(f))
    check('154_unique_cases',len(cases)==154 and len({c['case_id'] for c in cases})==154)
    check('13x11_and_posture11',all(sum(c['exercise_id']==eid for c in cases)==11 for eid in ids) and sum(c['exercise_id']=='POSTURE' for c in cases)==11)
    check('behavior_evidence',all(c['status'] in {'NOT_RUN','PASS','FAIL','BLOCKED'} and (c['status']=='NOT_RUN' or c['evidence_path']) for c in cases))
    plan=(ROOT/'docs/PLAN.md').read_text(encoding='utf-8'); days=[s.split('|') for s in plan.splitlines() if re.match(r'\| G\d+ /',s)]
    check('21days81hours',len(days)==21 and sum(int(r[3].strip()) for r in days)==81)
    for n in ['PLAN','DATASETS','TEST_PLAN']:
        txt=(ROOT/f'docs/{n}.md').read_text(encoding='utf-8');check(n+'_all13',all(f'| {i} |' in txt for i in ids))
    paths=list(ROOT.glob('*.md'))+list((ROOT/'docs').glob('*.md'))+[ROOT/'references/README.md',ROOT/'data/README.md',ROOT/'models/README.md',ROOT/'assets/ghosts/README.md']
    broken=[];stale=[]
    history={'DECISIONS.md','CHANGELOG.md','SCOPE_CHANGE_V3.md','SOURCE_CHECK.md'}
    for path in paths:
        txt=path.read_text(encoding='utf-8')
        for target in re.findall(r'\]\(([^)]+)\)',txt):
            if '://' in target or target.startswith('#'):continue
            target=target.split('#')[0]
            if target and not (path.parent/target).exists():broken.append(str(path.relative_to(ROOT))+' -> '+target)
        if path.name not in history and path.parent.name!='references' and has_obsolete_scope(txt):stale.append(str(path.relative_to(ROOT)))
    check('living_links',not broken,'; '.join(broken));check('no_obsolete_active_scope',not stale,'; '.join(stale))
    original=load('docs/source_inventory.json')['files']
    check('reference_bytes_preserved',all(hashlib.sha256((ROOT/e['path']).read_bytes()).hexdigest()==e['sha256'] for e in original if e['path'].startswith('references/')))
    snap=ROOT/'docs/archive/v2_before_v3_2026-12-04'; entries=load('docs/archive/v2_before_v3_2026-12-04/snapshot_manifest.json')['files']
    check('v2_snapshot_hashes',all(hashlib.sha256((snap/e['path']).read_bytes()).hexdigest()==e['sha256'] for e in entries))
    downloads=load('configs/downloads.json')['files']; chosen=[d for d in downloads if d['priority']=='required']
    check('three_large_archives',{(d['dataset_id'],d['filename']) for d in chosen if d['filename'].endswith('.zip')}=={('seven','Dataset Subject-wise.zip'),('rehab24','videos.zip'),('rehab26','jointSequences-mediapipe.zip')})
    check('required_exact_bytes',sum(d['size_bytes'] for d in chosen)==6451613131)
    check('raw_rehab26_deferred',any(d['dataset_id']=='rehab26' and d['filename']=='videos.zip' and d['priority']=='deferred' for d in downloads))
    valid=True
    for d in chosen:
        if d['local_downloaded']:
            algo,digest=d['checksum'].split(':',1)
            actual_size,actual_digest=file_checksum(ROOT/d['local_path'],algo)
            valid &= actual_size==d['size_bytes'] and actual_digest==digest
    check('local_metadata_sizes_hashes',valid)
    git=shutil.which('git')
    if git:
        probes=['data/raw/probe.mp4','data/processed/probe.npz','models/probe.task','.venv/probe.txt']
        result=subprocess.run([git,'check-ignore',*probes],cwd=ROOT,capture_output=True,text=True,timeout=10)
        check('large_files_gitignored',set(result.stdout.splitlines())==set(probes))
    return dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),scope_version='3.0',scope='contracts/metadata only; no model/UI/camera acceptance',passed=all(c['passed'] for c in checks),exercise_count=len(ex),test_case_count=len(cases),checks=checks)
if __name__=='__main__':
    result=validate();(ROOT/'results/v3_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2));raise SystemExit(0 if result['passed'] else 1)
