"""Evidence-based delivery inventory; no invented overall completion percentage."""
import csv,json,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.job_health import inspect_job


def effective_pipeline_state(pipeline_health, lifecycle_health):
    pipeline = pipeline_health.get('report') or {}
    owner = lifecycle_health.get('report') or {}
    stage = owner.get('stage')
    if lifecycle_health['observed_status'] == 'running':
        if stage in {'startup', 'environment_preflight', 'TRAIN_RGB', 'wait_for_existing_TRAIN', 'validation_plan', 'alignment_resolution'}:
            return dict(status='running_upstream_preparation', stage=stage, evidence='results/current13_lifecycle/latest.json')
        if stage == 'automatic_model_pipeline' and not pipeline_health['writer_active']:
            return dict(status='starting_model_pipeline', stage=stage, evidence='results/current13_lifecycle/latest.json')
    return dict(status=pipeline_health['observed_status'], stage=pipeline.get('stage'), evidence='results/current13_pipeline/latest.json')


def report():
    def load(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
    rgb=load('results/temporal_rgb_features/latest.json');registry=load('results/source_model_registry.json')
    counters=load('configs/counters.json');catalog=load('configs/exercises.json')
    with (ROOT/'tests/test_cases.csv').open(encoding='utf-8',newline='') as stream:cases=list(csv.DictReader(stream))
    joint_path=ROOT/'results/joint13_research/latest.json';joint=None
    if joint_path.exists():joint=load(json.loads(joint_path.read_text())['summary_path'])
    pilot_path=ROOT/'results/pose_domain_pilot/control_latest.json';pilot=None
    if pilot_path.exists():pilot=load(json.loads(pilot_path.read_text())['summary_path'])
    paired_path=ROOT/'results/pose_domain_pilot/paired_latest.json';paired=None
    if paired_path.exists():paired=load(json.loads(paired_path.read_text())['summary_path'])
    pilot_verified=False
    if pilot_path.exists():
        qa=(ROOT/json.loads(pilot_path.read_text())['summary_path']).parent/'verification.json'
        if qa.exists():pilot_verified=json.loads(qa.read_text())['passed']
    preflight_path=ROOT/'results/pose_domain_pilot/preflight_latest.json';preflight=None
    if preflight_path.exists():preflight=load(json.loads(preflight_path.read_text())['summary_path'])
    pilot_inputs_ready=bool(preflight and not preflight['plan']['paired_blockers'])
    current_path=ROOT/'results/rehab26_current_rgb/latest.json'
    current=load('results/rehab26_current_rgb/latest.json') if current_path.exists() else None
    alignment_path=ROOT/'results/rehab26_current_rgb/alignment_audit.json'
    alignment=load('results/rehab26_current_rgb/alignment_audit.json') if alignment_path.exists() else None
    resolution_path=ROOT/'results/rehab26_alignment_resolution/latest.json'
    resolution=load('results/rehab26_alignment_resolution/latest.json') if resolution_path.exists() else None
    pipeline_path=ROOT/'results/current13_pipeline/latest.json'
    pipeline=load('results/current13_pipeline/latest.json') if pipeline_path.exists() else None
    current_health=inspect_job(ROOT/'results/rehab26_current_rgb')
    pipeline_health=inspect_job(ROOT/'results/current13_pipeline')
    lifecycle_health=inspect_job(ROOT/'results/current13_lifecycle')
    active_pipeline=effective_pipeline_state(pipeline_health,lifecycle_health)
    published_alignment=bool(resolution and resolution['native_index_semantics_source_verified'])
    if paired and paired['paired_comparison_completed'] and published_alignment:
        pilot_state='published_native_frame_semantics_confirmed_not_domain_approval'
        pilot_detail='Publisher confirms row i = RGB frame i; skeleton suffix truncation does not shift repetition indexes. Single-source pose pilot is not anatomical/domain acceptance'
    elif paired and paired['paired_comparison_completed'] and alignment and not alignment['temporal_alignment_verified']:
        pilot_state='array_index_comparison_only_native_alignment_unverified'
        pilot_detail='RGB/legacy frame counts differ in '+str(alignment['mismatched_frame_counts'])+'/27 TRAIN views; index equality does not establish physical time alignment'
    elif paired and paired['paired_comparison_completed']:
        pilot_state='paired_pilot_complete_not_domain_approval';pilot_detail='Single-source pilot is not full domain/identity acceptance'
    elif pilot_verified and pilot_inputs_ready:
        pilot_state='control_verified_E13_inputs_ready';pilot_detail='RGB input paths present; paired checksum/coordinate comparison still pending'
    elif pilot_verified and paired:
        pilot_state='control_verified_E13_blocked';pilot_detail='Same-pipeline control is not E13 approval; required RGB inputs missing'
    else:
        pilot_state='pending';pilot_detail='No completed paired-domain acceptance'
    cards={status:sum(r['status']==status for r in cases) for status in sorted({r['status'] for r in cases})}
    form_candidate=None
    form_pointer=ROOT/'results/form_duration_trial/latest.json'
    if form_pointer.exists():
        form_summary_path=json.loads(form_pointer.read_text(encoding='utf-8'))['summary_path']
        form_summary=load(form_summary_path)
        form_qa_path=(ROOT/form_summary_path).with_name('verification.json')
        form_candidate=dict(run_id=form_summary['run_id'],status=form_summary['status'],
                            independently_verified=form_qa_path.exists() and json.loads(form_qa_path.read_text(encoding='utf-8')).get('passed',False),
                            conditional_validation=form_summary['conditional_validation'],
                            runtime_activation_allowed=form_summary['runtime_activation_allowed'],
                            evidence='docs/FORM_DURATION_RESULTS.md')
    rows=[dict(area='Scope and architecture',state='defined',evidence='AGENTS.md; configs/exercises.json',detail='13 mandatory exercises plus independent POSTURE'),
          dict(area='Selected RGB preprocessing',state='complete_for_existing_queue',evidence='results/temporal_rgb_features/latest.json',detail=str(rgb['prepared_videos'])+'/'+str(rgb['candidate_videos'])+' existing videos; REHAB26 RGB is additional, not included'),
          dict(area='Pose/camera/video and GUI',state='prototype_implemented',evidence='docs/PROTOTYPE.md; docs/INTEGRATED_ANALYSIS.md',detail='Local background pose, skeleton, selection, session and summary; full learned-model integration pending'),
          dict(area='Source recognition models',state='research_coverage_only',evidence='results/source_model_registry.json',detail=str(len(registry['recognition_training_coverage_union']))+'/13 union across separate source models; not overall acceptance'),
          dict(area='Joint13 recognizer',state='train_only_prototype' if joint else 'pending',evidence='results/joint13_research/latest.json',detail='No validation/test accuracy; source identity/domain gates open'),
          dict(area='Pose domain comparison',state=pilot_state,evidence='docs/POSE_DOMAIN_PILOT.md',detail=pilot_detail),
          dict(area='Form quality',state='insufficient',evidence='docs/REHAB24_CORE_TRAINING.md; docs/GROUPED_FORM_TRIAL.md',detail='Source research covers all13 only with differing/conditional units; reliable live form not accepted'),
          dict(area='Counters',state='engine_implemented_profiles_not_accepted',evidence='configs/counters.json',detail=str(sum(bool(p['enabled']) for p in counters['profiles'].values()))+'/13 active real exercise profiles'),
          dict(area='Ghost/framing',state='manual_flow_implemented_final_validation_pending',evidence='docs/PREPARATION_FLOW.md',detail=str(sum((ROOT/('assets/ghosts/'+e['id']+'.json')).exists() for e in catalog['exercises']))+'/13 static references; angle/source/form/start-pose acceptance incomplete'),
          dict(area='Posture',state='experimental_ui_and_timers',evidence='docs/INTEGRATED_ANALYSIS.md',detail='Appropriate/inappropriate/unmeasurable durations; natural/live and identity acceptance pending'),
          dict(area='Product acceptance',state='not_run',evidence='tests/test_cases.csv',detail=json.dumps(cards)),
          dict(area='Final PDF and PPTX',state='pending',evidence='docs/PLAN.md G20',detail='Final three-page report and presentation not prepared'),
          dict(area='Clean-install demo/performance',state='pending',evidence='docs/PLAN.md G18-G21',detail='Final camera FPS/p95, endurance and clean-install demo pending')]
    if current:
        rows.insert(2,dict(area='Additional REHAB26 TRAIN RGB preprocessing',state=current_health['observed_status'],
                          evidence='results/rehab26_current_rgb/latest.json',
                          detail=str(current['completed_videos'])+'/27 atomically completed raw pose/features; source labels assembled separately after published-index checks'))
    if form_candidate:
        rows.append(dict(area='Separate source-unit form candidate',state='research_verified_quality_insufficient' if form_candidate['independently_verified'] else 'verification_pending',
                         evidence=form_candidate['evidence'],detail='Conditional validation accuracy '+str(round(100*form_candidate['conditional_validation']['form']['accuracy'],2))+'%; not live accepted, recognition weights unchanged'))
    if (ROOT/'results/form_feedback/observability.json').exists():
        rows.append(dict(area='Form feedback and observability',state='delivery_boundary_implemented_no_accepted_live_provider',
                         evidence='docs/FORM_FEEDBACK_FLOW.md',
                         detail='Worker to UI/counter per-channel frame contract, unknown and localized-warning reset; 863 TRAIN recordings audited, no model quality acceptance'))
    if (ROOT/'results/source_video/smoke/replay_verification.json').exists():
        rows.append(dict(area='Registered source video model to GUI',state='offline_source_unit_delivery_implemented_not_live_acceptance',
                         evidence='docs/SOURCE_VIDEO_ANALYSIS.md',detail='232 frozen source units replayed; real RGB/Pose/Qt source result at EOF; no counter or frame-label transfer'))
    if (ROOT/'results/final_review/summary.json').exists():
        rows.append(dict(area='All remaining work except PDF/PPTX',state='not_completed_measured_blockers',
                         evidence='docs/DELIVERY_STATUS.md',detail='All13 count candidates evaluated, quality/GT gaps remain; camera unavailable, live form/recognizer and product acceptance open'))
    if pipeline or lifecycle_health.get('report'):
        rows.insert(3,dict(area='Automatic current13 comparison pipeline',state=active_pipeline['status'],
                          evidence=active_pipeline['evidence'],detail=str(active_pipeline['stage'])+'; candidate never activated automatically'))
    result=dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),schema='project_delivery_status_v1',overall_completion_percentage=None,
                reason='Research/code/check counts have different denominators; no approved weighted delivery percentage',
                required_exercises=13,posture_required=True,prepared_rgb_videos=rgb['prepared_videos'],rgb_queue_size=rgb['candidate_videos'],
                source_recognition_coverage=len(registry['recognition_training_coverage_union']),joint13_train_only_completed=bool(joint),
                pose_control_verified=pilot_verified,E13_paired_pilot_completed=paired['paired_comparison_completed'] if paired else False,
                E13_pilot_inputs_ready=pilot_inputs_ready,
                E13_paired_native_temporal_alignment_verified=published_alignment if resolution else alignment['temporal_alignment_verified'] if alignment else None,
                E13_paired_temporal_alignment_basis='publisher_native_video_frame_semantics' if published_alignment else 'unresolved',
                empirical_synchronization_revalidation_performed=False,
                current13_auto_pipeline_status=active_pipeline['status'],
                current13_auto_pipeline_stage=active_pipeline['stage'],
                current13_model_supervisor_observed_status=pipeline_health['observed_status'],
                current13_console_lifecycle_status=lifecycle_health['observed_status'],
                latest_source_unit_form_candidate=form_candidate,
                raw_writer_active=current_health['writer_active'],pipeline_writer_active=pipeline_health['writer_active'],
                rehab26_current_rgb_completed_videos=current['completed_videos'] if current else 0,
                rehab26_current_rgb_status=current_health['observed_status'],
                joint13_validation_evaluated=joint['validation_evaluated'] if joint else False,active_real_counter_profiles=sum(bool(p['enabled']) for p in counters['profiles'].values()),
                product_test_cards=len(cases),product_card_status_counts=cards,milestones=rows)
    out=ROOT/'results/project_status';out.mkdir(exist_ok=True);(out/'latest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='milestones'}))


if __name__=='__main__':report()
