"""Independent source/frame/control replay; E13 blockage cannot grant approval."""
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.analysis.pose_domain import compare_world_poses
from ai_fitness_coach.features.quality import JOINT_INDEX


def normalize(world,visibility):
    xyz=world[:,:,:3].astype(np.float32);valid=np.isfinite(world).all(2)&(world[:,:,3]>=visibility)
    output=np.zeros_like(xyz);result_mask=np.zeros_like(valid)
    for i in range(len(world)):
        scales=[np.linalg.norm(xyz[i,s]-xyz[i,h]) for s,h in [(11,23),(12,24)] if valid[i,s] and valid[i,h]]
        scale=float(np.mean(scales)) if scales else 0.
        if valid[i,23] and valid[i,24] and scale>1e-6:
            output[i,valid[i]]=(xyz[i,valid[i]]-(xyz[i,23]+xyz[i,24])/2)/scale;result_mask[i]=valid[i]
    return output,result_mask,valid


def verify(control_path,blocked_path):
    s=json.loads(control_path.read_text());blocked=json.loads(blocked_path.read_text());out=control_path.parent;checks={}
    def check(name,ok):
        checks[name]=bool(ok)
        if not ok:raise ValueError('Failed '+name)
    check('same_pipeline_control_status',s['mode']=='control' and s['status']=='same_pipeline_control_complete' and s['source']['reference_kind']=='cached_current_same_pipeline')
    check('frozen_protocol',sha256(out/'protocol.json')==sha256(ROOT/'configs/pose_domain_pilot.json'))
    check('control_code_input_hashes',all(sha256(ROOT/p)==h for p,h in s['provenance_sha256'].items()))
    check('blocked_code_input_hashes',all(sha256(ROOT/p)==h for p,h in blocked['provenance_sha256'].items()))
    check('sample_hash',sha256(out/'paired_samples.npz')==s['sample_artifact_sha256'])
    source=s['source'];check('source_rgb_hash',sha256(ROOT/source['rgb_path'])==s['source_rgb_sha256']==source['source_sha256'])
    check('reference_cache_hash',sha256(ROOT/source['reference_pose_path'])==s['reference_sha256']==source['pose_cache_sha256'])
    check('full_model_hash',sha256(ROOT/'models/pose_landmarker_full.task')==s['current_extractor']['model_sha256'])
    with (ROOT/'results/g6_group_review/source_local_proposals.csv').open(encoding='utf-8',newline='') as stream:roles={r['local_path']:r for r in csv.DictReader(stream)}
    check('control_original_train_role',source['partition']=='train' and roles[source['source_path']]['proposed_partition']=='train')
    target=s['plan']['paired'];check('target_original_train_role',target['partition']=='train' and roles[target['source_path']]['proposed_partition']=='train')
    with np.load(out/'paired_samples.npz',allow_pickle=False) as data:
        reference=data['reference_world'];current_prefix=data['current_prefix_world'];ids=data['sample_frame_indices'];times=data['prefix_timestamps_s']
    check('exact_sample_native_ids',np.array_equal(ids,np.arange(180,259)) and len(ids)==79)
    check('warmup_decoded_from_zero',len(current_prefix)==259==s['decoded_prefix_frames'] and np.array_equal(times,np.arange(259)/30))
    current=current_prefix[ids]
    with np.load(ROOT/source['reference_pose_path'],allow_pickle=False) as cached:
        check('reference_sample_replayed',np.array_equal(reference,cached['world_landmarks'][ids]))
        check('cached_frame_ids',np.array_equal(cached['frame_indices'][ids],ids))
        check('identical_extractor_spec',json.loads(str(cached['metadata_json']))['extractor']==s['current_extractor'])
    profile=next(p for p in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises'] if p['id']==source['exercise_id'])
    metrics=compare_world_poses(reference,current,ids,ids,reference_space='world_xyz',current_space='world_xyz',profile=profile,visibility=.7)
    check('all_reported_metrics_replayed',metrics==s['comparison'])
    a,am,av=normalize(reference,.7);b,bm,bv=normalize(current,.7);common=am&bm;errors=np.linalg.norm(a-b,axis=2)[common]
    expected=s['comparison']['normalized_joint_error_torso_units']
    check('independent_normalized_joint_count',len(errors)==expected['count']==2607)
    check('independent_normalized_joint_error',np.isclose(errors.mean(),expected['mean'],atol=1e-7) and np.isclose(errors.max(),expected['maximum'],atol=1e-7))
    check('visibility_masks_replayed',int((av&bv).sum())==s['comparison']['common_visible'] and float((av==bv).mean())==s['comparison']['visibility_mask_agreement'])
    check('same_pipeline_target_world_equal',np.array_equal(reference,current))
    for name,names in profile['measurement_joint_sets'].items():
        joints=[JOINT_INDEX[n] for n in names]
        check('required_chain_'+name,int((av&bv)[:,joints].all(1).sum())==s['comparison']['required_chain_counts'][name]['common_frames'])
    zeros=np.zeros_like(reference)
    empty=compare_world_poses(zeros,zeros,ids,ids,reference_space='world_xyz',current_space='world_xyz',profile=profile)
    check('unmeasurable_not_false_zero',empty['normalized_joint_error_torso_units']['mean'] is None and empty['angle_error_degrees']['mean'] is None)
    check('E13_blocked_no_reference_or_extractor',blocked['mode']=='paired' and blocked['status']=='blocked_missing_verified_E13_RGB'
          and blocked['reference_coordinate_arrays_opened']==0 and blocked['current_extractor_started'] is False and blocked['paired_comparison_completed'] is False and bool(blocked['plan']['paired_blockers']))
    check('no_domain_runtime_fit_approval',all(r['domain_equivalence_verified'] is False and r['runtime_activation_allowed'] is False
          and r['new_model_fits']==0 and r['validation_arrays_opened']==r['test_arrays_opened']==0 for r in [s,blocked]))
    check('registry_unchanged',sha256(ROOT/'results/source_model_registry.json')==s['source_registry_sha256']==blocked['source_registry_sha256'])
    report=dict(passed=all(checks.values()),checks=checks,control_sample_frames=79,control_decoded_frames=259,
                E13_paired_comparison_completed=False,blocked_summary_sha256=sha256(blocked_path),control_summary_sha256=sha256(control_path),
                verifier_sha256=sha256(Path(__file__)),domain_equivalence_verified=False)
    (out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='checks'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('control',type=Path);parser.add_argument('blocked',type=Path);args=parser.parse_args();verify(args.control,args.blocked)
