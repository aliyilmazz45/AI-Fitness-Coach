"""Bounded frame-aligned source-pose pilot; blocked E13 is never substituted."""
import argparse,csv,hashlib,json,sys,time,uuid,zipfile
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import cv2
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.analysis.pose_domain import compare_world_poses,require_training_source
from extract_pose_cache import extractor_spec


def read(path,delimiter=','):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream,delimiter=delimiter))


def plan_sources(config):
    legacy=json.loads((ROOT/config['legacy_index']).read_text());roles={r['local_path']:r for r in read(config['source_roles'])}
    target=min((r for r in legacy['recordings'] if r['partition']=='train' and r['exercise_id']==config['target_exercise_id']),key=lambda r:r['source_path'])
    require_training_source(target,source_id='rehab26',exercise_id='E13')
    record=Path(target['source_path']).stem.rsplit('_cam',1)[0]
    annotation=min((r for r in read('data/raw/rehab26/metadata/Segmentation.csv',';') if r['video_id']==record),key=lambda r:int(r['first_frame']))
    first=int(annotation['first_frame']);last=min(int(annotation['last_frame']),first+config['sample_frames']-1)
    member='videos/'+record.split('_')[0]+'/'+Path(target['source_path']).name.replace('_3d.npy','.mp4')
    paired=dict(target,sample_first_frame=first,sample_last_frame=last,rgb_path='data/raw/rehab26/extracted/'+member,archive_member=member,
                reference_kind='rehab26_legacy_world',reference_coordinate_space='world_xyz')
    rgb=json.loads((ROOT/config['rgb_feature_inventory']).read_text())
    candidate=min((r for r in rgb['records'] if r['source_id']=='rehab24' and r['exercise_id']==config['control_exercise_id'] and roles[r['source_path']]['proposed_partition']=='train'),key=lambda r:r['source_path'])
    source=next(r for r in read('results/g4_data_audit/video_manifest.csv') if r['local_path']==candidate['source_path'])
    annotation=min((r for r in read('data/raw/rehab24/metadata/Segmentation.csv',';') if r['video_id']==source['recording_id']),key=lambda r:int(r['first_frame']))
    control=dict(candidate,partition='train',subject_id=roles[candidate['source_path']]['group_id'],rgb_path=candidate['source_path'],
                 reference_pose_path='data/interim/rgb_pose_cache/'+candidate['pose_cache_key']+'.npz',
                 sample_first_frame=int(annotation['first_frame']),sample_last_frame=int(annotation['first_frame'])+config['sample_frames']-1,
                 reference_kind='cached_current_same_pipeline',reference_coordinate_space='world_xyz',fps=float(source['fps']))
    require_training_source(control,source_id='rehab24',exercise_id='E10')
    missing=[]
    if not (ROOT/paired['rgb_path']).is_file():missing.append('E13 RGB source missing: '+paired['rgb_path'])
    if not (ROOT/config['rgb_archive']).is_file():missing.append('Official RGB archive missing: '+config['rgb_archive'])
    return dict(control=control,paired=paired,paired_blockers=missing,domain_equivalence_verified=False,
                paired_reference_arrays_opened=False)


def verify_official_rgb(config,source):
    archive=ROOT/config['rgb_archive'];digest=hashlib.md5()
    with archive.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):digest.update(block)
    if digest.hexdigest()!=config['rgb_archive_md5']:raise ValueError('Official RGB archive checksum mismatch')
    member_digest=hashlib.sha256()
    with zipfile.ZipFile(archive) as zipped:
        with zipped.open(source['archive_member']) as stream:
            for block in iter(lambda:stream.read(2**20),b''):member_digest.update(block)
    if member_digest.hexdigest()!=sha256(ROOT/source['rgb_path']):raise ValueError('RGB file does not match official archive member')
    return member_digest.hexdigest()


def extract_prefix(source,config):
    from ai_fitness_coach.pose.landmarker import PoseEstimator
    path=ROOT/source['rgb_path'];capture=cv2.VideoCapture(str(path));estimator=None
    last=source['sample_last_frame'];world=np.zeros((last+1,33,4),np.float32);image=np.zeros_like(world)
    try:
        if not capture.isOpened():raise ValueError('Cannot open audited source RGB')
        fps=float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or not np.isclose(fps,30.,rtol=1e-7):raise ValueError('Expected source 30 FPS, no fallback')
        estimator=PoseEstimator(ROOT/config['model_path'])
        for frame_index in range(last+1):
            ok,frame=capture.read()
            if not ok:raise ValueError('Source RGB ended before fixed sample')
            if int(round(capture.get(cv2.CAP_PROP_POS_FRAMES)))-1!=frame_index:raise ValueError('Nonsequential source decode')
            a,b=estimator.predict(frame,frame_index*1000/fps)
            if (a is None)!=(b is None):raise ValueError('Incomplete image/world output')
            if b is not None:image[frame_index]=a;world[frame_index]=b
    finally:
        capture.release()
        if estimator is not None:estimator.close()
    return world,image


def run(mode):
    config_path=ROOT/'configs/pose_domain_pilot.json';config=json.loads(config_path.read_text());plan=plan_sources(config)
    if config['automatic_domain_approval_allowed'] or config['training_allowed'] or config['runtime_activation_allowed']:
        raise ValueError('Pilot cannot grant model/domain/runtime approval')
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8];out=ROOT/'results/pose_domain_pilot'/run_id;out.mkdir(parents=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2));(out/'protocol.json').write_bytes(config_path.read_bytes())
    paths=['configs/pose_domain_pilot.json',config['legacy_index'],config['rgb_feature_inventory'],config['source_roles'],
           'scripts/run_pose_domain_pilot.py','src/ai_fitness_coach/analysis/pose_domain.py','src/ai_fitness_coach/features/world.py',
           'src/ai_fitness_coach/pose/landmarker.py','src/ai_fitness_coach/data/pose_cache.py',
           'data/raw/rehab26/metadata/Segmentation.csv','data/raw/rehab24/metadata/Segmentation.csv','configs/exercises.json']
    summary=dict(run_id=run_id,mode=mode,provenance_sha256={p:sha256(ROOT/p) for p in paths},plan=plan,
                 validation_arrays_opened=0,test_arrays_opened=0,new_model_fits=0,new_camera_data=False,
                 domain_equivalence_verified=False,runtime_activation_allowed=False,
                 source_registry_sha256=sha256(ROOT/'results/source_model_registry.json'))
    if mode=='preflight' or (mode=='paired' and plan['paired_blockers']):
        summary.update(status='preflight_only' if mode=='preflight' else 'blocked_missing_verified_E13_RGB',paired_comparison_completed=False,
                       reference_coordinate_arrays_opened=0,current_extractor_started=False)
    else:
        source=plan['control' if mode=='control' else 'paired'];require_training_source(source,source_id='rehab24' if mode=='control' else 'rehab26',exercise_id='E10' if mode=='control' else 'E13')
        spec=extractor_spec(ROOT/config['model_path']);source_sha=sha256(ROOT/source['rgb_path']);reference_sha=None
        first,last=source['sample_first_frame'],source['sample_last_frame'];indices=np.arange(first,last+1,dtype=np.int64)
        if mode=='control':
            if source_sha!=source['source_sha256']:raise ValueError('TRAIN control RGB source changed')
            cache=ROOT/source['reference_pose_path'];reference_sha=sha256(cache)
            if reference_sha!=source['pose_cache_sha256']:raise ValueError('Control pose cache changed')
            with np.load(cache,allow_pickle=False) as poses:
                metadata=json.loads(str(poses['metadata_json']))
                if metadata['extractor']!=spec:raise ValueError('Control extractor differs from cached extractor')
                if not np.array_equal(poses['frame_indices'][first:last+1],indices):raise ValueError('Control native frame IDs mismatch')
                reference=poses['world_landmarks'][first:last+1]
        else:
            verify_official_rgb(config,source);reference_sha=sha256(ROOT/source['source_path'])
            if reference_sha!=source['source_sha256']:raise ValueError('Legacy reference changed')
            legacy=np.load(ROOT/source['source_path'],mmap_mode='r',allow_pickle=False)
            if legacy.shape[1:]!=(33,4) or last>=len(legacy):raise ValueError('Legacy source frame bounds mismatch')
            reference=np.asarray(legacy[first:last+1])
        started=time.perf_counter();world,image=extract_prefix(source,config)
        profiles={r['id']:r for r in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
        comparison=compare_world_poses(reference,world[first:last+1],indices,indices,
                                       reference_space='world_xyz',current_space='world_xyz',profile=profiles[source['exercise_id']],visibility=config['visibility'])
        np.savez_compressed(out/'paired_samples.npz',reference_world=reference,current_prefix_world=world,current_prefix_image=image,
                            sample_frame_indices=indices,prefix_timestamps_s=np.arange(len(world))/30.)
        summary.update(status='same_pipeline_control_complete' if mode=='control' else 'paired_E13_pilot_complete_not_domain_approval',
                       comparison=comparison,current_extractor=spec,source=source,source_rgb_sha256=source_sha,reference_sha256=reference_sha,
                       decoded_prefix_frames=len(world),elapsed_extraction_s=time.perf_counter()-started,reference_coordinate_arrays_opened=1,
                       current_extractor_started=True,paired_comparison_completed=mode=='paired',sample_artifact_sha256=sha256(out/'paired_samples.npz'))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));(out.parent/(mode+'_latest.json')).write_text(json.dumps(dict(run_id=run_id,summary_path=(out/'summary.json').relative_to(ROOT).as_posix()),indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['plan','provenance_sha256']},indent=2));return 2 if summary['status']=='blocked_missing_verified_E13_RGB' else 0


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['preflight','control','paired'],default='preflight');args=parser.parse_args();sys.exit(run(args.mode))
