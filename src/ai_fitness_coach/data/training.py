"""Window/label contracts and protocol gates; no test coordinate access."""
from collections import defaultdict
import numpy as np
from ai_fitness_coach.data.groups import require_approved_split


CATALOG_IDS=tuple(f'E{i:02d}' for i in range(1,14))
PILOT_IDS=('E01','E10','E13')


def validate_source_roles(records):
    people=defaultdict(set);captures=defaultdict(set)
    for r in records:
        if r['proposed_partition'] not in {'train','validation','test'}:raise ValueError('Invalid partition')
        people[r['subject_id']].add(r['proposed_partition'])
        captures[r['capture_group_id']].add(r['proposed_partition'])
    if any(len(v)!=1 for v in list(people.values())+list(captures.values())):
        raise ValueError('Participant/recording camera views cross partitions')
    return {p:next(iter(v)) for p,v in people.items()}


def validate_training_index(index,protocol,approval=None):
    if index.get('schema')!='temporal_window_index_v1':raise ValueError('Unsupported window index')
    records=index['windows']
    if not records or any(r['partition'] not in {'train','validation'} for r in records):
        raise ValueError('Training index may contain only train and validation windows')
    recordings=index.get('recordings',[])
    if not recordings or any(r['partition'] not in {'train','validation'} for r in recordings):
        raise ValueError('Test feature recordings must never be opened by training')
    files={r['feature_path']:r['partition'] for r in recordings}
    by_file={r['feature_path']:r for r in recordings}
    if len(files)!=len(recordings):raise ValueError('A recording appears in multiple folds')
    if any(r['feature_path'] not in files or files[r['feature_path']]!=r['partition'] for r in records):
        raise ValueError('Window and recording partition mismatch')
    if any(r['partition'] not in {'train','validation'} for r in index.get('reference_views',[])):
        raise ValueError('Test references do not belong in a training/evaluation index')
    if index.get('class_schema_version')!=3 or tuple(index['catalog_ids'])!=CATALOG_IDS:raise ValueError('Exact V3 13-class catalog required')
    if protocol=='rehab26_pilot':
        if (index['protocol']!=protocol or index['status']!='source_local_pilot_not_full_13_acceptance'
                or set(index['supported_exercise_ids'])!=set(PILOT_IDS)
                or any(r['source_id']!='rehab26' for r in records)):
            raise ValueError('Pilot must remain an explicit source-local three-of-thirteen experiment')
    elif protocol=='full_13':
        require_approved_split(approval or {})
        if index['protocol']!=protocol or index['status']!='approved_for_training':raise ValueError('Full training index is unapproved')
        if set(index['supported_exercise_ids'])!=set(CATALOG_IDS):raise ValueError('Full training must cover all 13')
    else:raise ValueError('Unknown training protocol')
    roles=defaultdict(set);captures=defaultdict(set)
    for row in records:
        if row['class_index']!=CATALOG_IDS.index(row['exercise_id']):raise ValueError('Class index mismatch')
        if row['form_target'] not in {-1,0,1}:raise ValueError('Invalid form target')
        if row['annotation_unit']!='repetition' and row['form_target']!=-1:
            raise ValueError('Video labels cannot silently become repetition form targets')
        if (row['window_start']<0 or row['window_stop']>by_file[row['feature_path']]['frames']
                or row['window_stop']-row['window_start']!=index['settings']['window_frames']):
            raise ValueError('Invalid or out-of-bounds window')
        roles[row['subject_id']].add(row['partition']);captures[row['capture_group_id']].add(row['partition'])
    if any(len(v)>1 for v in list(roles.values())+list(captures.values())):raise ValueError('Window group leakage')
    for partition in ['train','validation']:
        if {r['exercise_id'] for r in records if r['partition']==partition}!=set(index['supported_exercise_ids']):
            raise ValueError('Missing required class coverage')


def repetition_windows(features,times,references,settings):
    x=np.asarray(features);times=np.asarray(times)
    if x.ndim!=2 or x.shape[1]!=314 or times.shape!=(len(x),) or np.any(np.diff(times)<=0):
        raise ValueError('Invalid feature sequence')
    length=settings['window_frames'];stride=settings['stride_frames']
    if length<2 or stride<1:raise ValueError('Invalid window settings')
    windows=[];excluded=defaultdict(int)
    for ref in references:
        if ref['frame_indexing']!='0_based_inclusive' or ref['interval_check']!='in_bounds':
            excluded['unverified_interval']+=1;continue
        first,last=int(ref['first_frame']),int(ref['last_frame'])
        if first<0 or last<first:raise ValueError('Invalid reference interval')
        start=int(np.searchsorted(times,first/30,side='left'))
        stop=int(np.searchsorted(times,last/30+1e-10,side='right'))
        count=0
        for a in range(start,stop-length+1,stride):
            b=a+length;part=x[a:b]
            if (float(part[:,313].mean())<settings['minimum_normalized_fraction']
                    or float(part[:,132:165].mean())<settings['minimum_mean_joint_fraction']):
                excluded['low_pose_quality_windows']+=1;continue
            windows.append(dict(window_start=a,window_stop=b,physical_rep_id=ref['physical_rep_id'],
                form_target={'correct':0,'incorrect':1}.get(ref['form_label'],-1),annotation_unit='repetition',
                source_form=ref['form_label'],reference_first_frame=first,reference_last_frame=last))
            count+=1
        if not count:excluded['references_without_usable_window']+=1
    return windows,dict(excluded)


def require_full_runtime_checkpoint(metadata):
    if (metadata.get('num_exercise_classes')!=13 or tuple(metadata.get('catalog_ids',[]))!=CATALOG_IDS
            or metadata.get('class_schema_version')!=3 or metadata.get('coordinate_space')!='world_xyz'
            or metadata.get('feature_schema')!='world_torso_v1' or metadata.get('feature_dim')!=314
            or set(metadata.get('trained_exercise_ids',[]))!=set(CATALOG_IDS)
            or set(metadata.get('form_trained_exercise_ids',[]))!=set(CATALOG_IDS)
            or metadata.get('runtime_activation_allowed') is not True):
        raise ValueError('Incomplete or unvalidated checkpoint cannot activate the 13-exercise runtime')
