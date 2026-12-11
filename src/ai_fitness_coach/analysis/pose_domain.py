"""Frame-aligned world-pose differences without invented missing joints."""
import numpy as np
from ai_fitness_coach.features.world import encode_sequence
from ai_fitness_coach.features.quality import JOINT_INDEX


def _summary(values):
    x=np.asarray(values,dtype=float)
    if not len(x):return dict(count=0,mean=None,median=None,p95=None,maximum=None)
    return dict(count=len(x),mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),maximum=float(x.max()))


def compare_world_poses(reference,current,reference_ids,current_ids,*,reference_space,current_space,profile,visibility=.7):
    if reference_space!='world_xyz' or current_space!='world_xyz':raise ValueError('Image/pixel coordinates cannot enter world comparison')
    a=np.asarray(reference);b=np.asarray(current);ra=np.asarray(reference_ids);rb=np.asarray(current_ids)
    if (a.ndim!=3 or a.shape[1:]!=(33,4) or a.shape!=b.shape or not len(a)
            or ra.shape!=(len(a),) or rb.shape!=ra.shape or not np.issubdtype(ra.dtype,np.integer)
            or not np.issubdtype(rb.dtype,np.integer) or not np.array_equal(ra,rb)
            or np.any(np.diff(ra)<=0) or (ra<0).any()):raise ValueError('Native frames must align exactly')
    if not np.isfinite(visibility) or not 0<=visibility<=1:raise ValueError('Invalid visibility threshold')
    av=np.isfinite(a).all(2)&(a[:,:,3]>=visibility);bv=np.isfinite(b).all(2)&(b[:,:,3]>=visibility)
    common=av&bv;union=av|bv
    times=ra/30.
    af=encode_sequence(a,times,coordinate_space='world_xyz',visibility=visibility)
    bf=encode_sequence(b,times,coordinate_space='world_xyz',visibility=visibility)
    normalized=(af[:,132:165]>.5)&(bf[:,132:165]>.5)
    delta=np.linalg.norm(af[:,:99].reshape(-1,33,3)-bf[:,:99].reshape(-1,33,3),axis=2)
    angles=(af[:,305:313]>.5)&(bf[:,305:313]>.5)
    angle_delta=np.abs(af[:,297:305]-bf[:,297:305])*180.
    chains={name:[JOINT_INDEX[n] for n in names] for name,names in profile['measurement_joint_sets'].items()}
    chain_stats={name:dict(reference_frames=int(av[:,joints].all(1).sum()),current_frames=int(bv[:,joints].all(1).sum()),
                           common_frames=int(common[:,joints].all(1).sum())) for name,joints in chains.items()}
    return dict(frames=len(a),first_native_frame=int(ra[0]),last_native_frame=int(ra[-1]),visibility_threshold=visibility,
                joint_frame_pairs=len(a)*33,reference_visible=int(av.sum()),current_visible=int(bv.sum()),common_visible=int(common.sum()),
                visibility_mask_agreement=float((av==bv).mean()),visible_jaccard=float(common.sum()/union.sum()) if union.any() else None,
                normalization_reference_frames=int(af[:,313].sum()),normalization_current_frames=int(bf[:,313].sum()),
                normalized_joint_error_torso_units=_summary(delta[normalized]),angle_error_degrees=_summary(angle_delta[angles]),
                required_chain_counts=chain_stats,domain_equivalence_verified=False,runtime_activation_allowed=False)


def require_training_source(row,*,source_id,exercise_id):
    if (row.get('partition')!='train' or row.get('source_id')!=source_id or row.get('exercise_id')!=exercise_id):
        raise ValueError('Pilot must use the selected original TRAIN source')
    if source_id=='rehab26' and not row['source_path'].endswith('_3d.npy'):
        raise ValueError('Only source world NPY can be the legacy reference')
