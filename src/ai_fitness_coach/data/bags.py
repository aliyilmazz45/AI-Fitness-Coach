"""Source-unit supervision: a video/rep view owns one label, not its windows."""
from collections import Counter, defaultdict
import numpy as np
from ai_fitness_coach.data.training import CATALOG_IDS, PILOT_IDS
from ai_fitness_coach.data.groups import require_approved_split


def quality_windows(features, settings, *, start=0, stop=None):
    x=np.asarray(features); stop=len(x) if stop is None else stop
    if x.ndim!=2 or x.shape[1]!=314 or not 0<=start<=stop<=len(x):
        raise ValueError('Invalid feature shape/range')
    length=settings['window_frames'];stride=settings['stride_frames']
    if length<2 or stride<1:raise ValueError('Invalid temporal window settings')
    return [dict(window_start=a,window_stop=a+length)
        for a in range(start,stop-length+1,stride)
        if np.isfinite(x[a:a+length]).all()
        and x[a:a+length,313].mean()>=settings['minimum_normalized_fraction']
        and x[a:a+length,132:165].mean()>=settings['minimum_mean_joint_fraction']]


def from_repetition_index(index):
    """Existing approved-source interval windows become one bag per reference view."""
    grouped=defaultdict(list)
    for w in index['windows']:
        grouped[(w['source_path'],w['physical_rep_id'])].append(
            dict(window_start=w['window_start'],window_stop=w['window_stop']))
    bags=[]
    for ref in index['reference_views']:
        row=dict(ref); row['bag_id']=ref['source_path']+'::'+ref['physical_rep_id']
        row['annotation_unit']='repetition';row['windows']=grouped[(ref['source_path'],ref['physical_rep_id'])]
        bags.append(row)
    return bags


def validate_bag_index(index, *, approval=None):
    if (index.get('schema')!='temporal_bag_index_v1' or index.get('class_schema_version')!=3
            or tuple(index.get('catalog_ids',[]))!=CATALOG_IDS):raise ValueError('Invalid bag index schema')
    protocol=index['protocol']; supported=set(index['supported_exercise_ids'])
    if protocol=='rehab26_bag_pilot':
        if supported!=set(PILOT_IDS) or {b['source_id'] for b in index['bags']}!={'rehab26'}:
            raise ValueError('REHAB26 bag pilot scope mismatch')
    elif protocol=='seven_bag_pilot':
        if supported!=set(CATALOG_IDS[:7]) or {b['source_id'] for b in index['bags']}!={'seven'}:
            raise ValueError('Seven pilot requires all seven source movements')
    elif protocol=='rehab24_recognition_pilot':
        if (supported!={'E01','E08','E09','E10','E11','E12'}
                or {b['source_id'] for b in index['bags']}!={'rehab24'}
                or any(b['annotation_unit']!='video' or b['form_target']!=-1 for b in index['bags'])):
            raise ValueError('REHAB24 video recognition must not invent video/repetition form labels')
    elif protocol=='full_13_bags':
        require_approved_split(approval or {})
        if supported!=set(CATALOG_IDS) or index.get('status')!='approved_for_training':
            raise ValueError('Full-13 bag training requires complete approved assembly')
    else:raise ValueError('Unknown bag protocol')
    if index.get('runtime_activation_allowed') is not False:raise ValueError('Research runtime must stay closed')
    recordings=index['recordings'];by_path={r['feature_path']:r for r in recordings}
    if len(recordings)!=len(by_path):raise ValueError('Duplicate feature recording')
    if not recordings or any(r['partition'] not in {'train','validation'} for r in recordings):
        raise ValueError('Never load test recordings')
    roles=defaultdict(set); captures=defaultdict(set);source_hashes=defaultdict(set)
    for r in recordings:
        roles[r['subject_id']].add(r['partition']);captures[r['capture_group_id']].add(r['partition'])
        source_hashes[r['source_sha256']].add(r['partition'])
    if any(len(v)>1 for v in list(roles.values())+list(captures.values())+list(source_hashes.values())):
        raise ValueError('Participant/camera/content split leakage')
    seen=set();covered=defaultdict(set)
    for b in index['bags']:
        if b['bag_id'] in seen:raise ValueError('Duplicate labeled bag')
        seen.add(b['bag_id']);r=by_path.get(b['feature_path'])
        if not r or any(b[k]!=r[k] for k in ['partition','source_id','source_path','subject_id','capture_group_id','exercise_id']):
            raise ValueError('Bag and source recording mismatch')
        if b['exercise_id'] not in supported or b['class_index']!=CATALOG_IDS.index(b['exercise_id']):
            raise ValueError('Wrong bag class')
        if b['annotation_unit'] not in {'video','repetition'} or b['form_target'] not in {-1,0,1}:
            raise ValueError('Invalid label unit/target')
        if b['source_id']=='seven' and b['annotation_unit']!='video':raise ValueError('Seven form is video-level only')
        if b['source_id']=='rehab26' and b['annotation_unit']!='repetition':raise ValueError('Expected repetition label')
        if b['source_id']=='rehab24' and b['annotation_unit']=='video' and b['form_target']!=-1:
            raise ValueError('Mixed REHAB24 repetitions cannot become a video form target')
        for w in b['windows']:
            a,z=w['window_start'],w['window_stop']
            if a<0 or z>r['frames'] or z-a!=index['settings']['window_frames']:
                raise ValueError('Bag window out of bounds')
            if 'form_target' in w:raise ValueError('Bag targets must not be copied to windows')
        if b['windows']:covered[b['partition']].add(b['exercise_id'])
    if any(covered[p]!=supported for p in ['train','validation']):raise ValueError('Missing train/validation class windows')
    return dict(bags=len(seen),empty_bags=sum(not b['windows'] for b in index['bags']),
                annotation_units=dict(Counter(b['annotation_unit'] for b in index['bags'])))
