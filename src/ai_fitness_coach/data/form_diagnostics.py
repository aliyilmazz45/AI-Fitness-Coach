"""Train-only descriptive visibility and matched-source form diagnostics."""
from collections import defaultdict
import numpy as np
from ai_fitness_coach.features.quality import JOINT_INDEX


def longest_run(mask):
    mask=np.asarray(mask,bool)
    if mask.ndim!=1:raise ValueError('Expected frame mask')
    changes=np.diff(np.r_[False,mask,False].astype(int))
    return int(np.max(np.flatnonzero(changes==-1)-np.flatnonzero(changes==1))) if mask.any() else 0


def visibility_diagnosis(features, profile, *, partition):
    if partition!='train':raise ValueError('New coordinate diagnosis is TRAIN only')
    x=np.asarray(features)
    if x.ndim!=2 or x.shape[1]!=314 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite world_torso_v1 features')
    valid=(x[:,132:165]>.5)&(x[:,313:314]>.5)
    sets=profile['measurement_joint_sets']
    chains={k:valid[:,[JOINT_INDEX[n] for n in names]].all(1) for k,names in sets.items()}
    core=np.logical_or.reduce(list(chains.values()))
    joints=sorted({n for names in sets.values() for n in names})
    thirds=np.array_split(core,3)
    return dict(frames=len(x),core_fraction=float(core.mean()),normalization_fraction=float(x[:,313].mean()),
        chain_fractions={k:float(v.mean()) for k,v in chains.items()},
        missing_by_joint={n:int((~valid[:,JOINT_INDEX[n]]).sum()) for n in joints},
        blocked_frame_missing_by_joint={n:int((~core&~valid[:,JOINT_INDEX[n]]).sum()) for n in joints},
        raw_visibility_missing_by_joint={n:int((x[:,99+JOINT_INDEX[n]]<.7).sum()) for n in joints},
        core_fraction_by_third=[float(v.mean()) if len(v) else None for v in thirds],
        longest_core_run_frames=longest_run(core),longest_missing_run_frames=longest_run(~core),
        coordinate_space='world_torso_v1',missing_counts_overlap=True)


def match_source_pairs(rows):
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        if row['partition']!='train':raise ValueError('Form-pair analysis must remain TRAIN only')
        if row['form_target'] not in {0,1}:raise ValueError('Expected source-video form label')
        key=(row['source_subject_id'],row['exercise_id'],row['camera_view'])
        groups[key][row['form_target']].append(row)
    pairs=[];unmatched=[];ambiguous=[]
    for key,labels in sorted(groups.items()):
        if any(len(v)>1 for v in labels.values()):ambiguous.append(key);continue
        if set(labels)!={0,1}:unmatched.append(key);continue
        correct,incorrect=labels[0][0],labels[1][0]
        if correct['subject_group']!=incorrect['subject_group']:
            raise ValueError('Matched source IDs have contradictory conservative groups')
        pairs.append((correct,incorrect))
    return pairs,dict(paired_source_cells=len(pairs),unmatched_source_cells=len(unmatched),
                      ambiguous_source_cells=len(ambiguous),independent_physical_repetitions_asserted=False)


def paired_feature_effect(pairs, feature_index):
    values=[];groups=set()
    for correct,incorrect in pairs:
        a,b=correct['vector'][feature_index],incorrect['vector'][feature_index]
        if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):continue
        values.append((float(a),float(b)));groups.add(correct['subject_group'])
    if not values:return dict(pairs=0,source_groups=0,median_bad_minus_good=None,direction_consistency=None,robust_effect=None)
    x=np.asarray(values);delta=x[:,1]-x[:,0];moving=np.abs(delta)>1e-8
    consistency=float(max((delta[moving]>0).mean(),(delta[moving]<0).mean())) if moving.any() else .5
    scale=float(np.quantile(x[:,0],.75)-np.quantile(x[:,0],.25))
    return dict(pairs=len(values),source_groups=len(groups),median_bad_minus_good=float(np.median(delta)),
        direction_consistency=consistency,robust_effect=float(np.median(delta)/scale) if scale>1e-8 else None,
        correct_median=float(np.median(x[:,0])),incorrect_median=float(np.median(x[:,1])))
