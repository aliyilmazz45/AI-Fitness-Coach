"""Conditional rep interiors under explicit index hypotheses, never repaired GT."""
from numbers import Integral
import numpy as np
from ai_fitness_coach.data.bags import quality_windows
from ai_fitness_coach.data.training import CATALOG_IDS


HYPOTHESES = ('zero_inclusive', 'one_inclusive', 'zero_half_open', 'one_half_open')


def common_core(first, last, native_frames):
    """Half-open intersection. Invalid alternatives quarantine the whole reference."""
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in (first,last,native_frames)):
        raise ValueError('Frame indices/count must be integers')
    candidates = {
        'zero_inclusive': (first, last+1),
        'one_inclusive': (first-1, last),
        'zero_half_open': (first, last),
        'one_half_open': (first-1, last-1),
    }
    legal = {k: 0 <= a < z <= native_frames for k,(a,z) in candidates.items()}
    result = dict(hypotheses={k:list(v) for k,v in candidates.items()}, in_bounds=legal,
                  core_start=None, core_stop=None, exact_boundary_verified=False)
    if not all(legal.values()):
        return dict(result, status='quarantined_invalid_hypothesis')
    start=max(a for a,z in candidates.values());stop=min(z for a,z in candidates.values())
    if start>=stop:
        return dict(result, status='empty_intersection')
    return dict(result, core_start=start, core_stop=stop, status='conditional_common_core')


def causal_feature_support(native_times, *, target_hz=20., max_age_s=.1):
    """Reproduce the fixed cache's causal source frame assignment without coordinates."""
    times=np.asarray(native_times,dtype=np.float64)
    if (times.ndim!=1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times)<=0) or not np.isfinite(target_hz) or target_hz<=0
            or not np.isfinite(max_age_s) or max_age_s<0):
        raise ValueError('Invalid native timeline')
    grid=times[0]+np.arange(int(np.floor((times[-1]-times[0])*target_hz+1e-8))+1)/target_hz
    indices=np.searchsorted(times,grid+1e-10,side='right')-1
    ages=grid-times[indices]
    usable=(indices>=0)&(ages>=-1e-10)&(ages<=max_age_s+1e-10)
    return grid,indices,usable


def core_windows(features, core, native_indices, usable, settings):
    """Keep each current source frame AND its velocity predecessor inside the core."""
    x=np.asarray(features);indices=np.asarray(native_indices);usable=np.asarray(usable)
    if (x.ndim!=2 or x.shape[1]!=314 or indices.shape!=(len(x),)
            or usable.shape!=(len(x),) or usable.dtype!=np.bool_
            or not np.issubdtype(indices.dtype,np.integer)):
        raise ValueError('Feature/source support mismatch')
    if core['status']!='conditional_common_core':
        return []
    a,z=core['core_start'],core['core_stop']
    safe=usable & (indices-1>=a) & (indices<z)
    positions=np.flatnonzero(safe)
    if not len(positions):return []
    candidates=quality_windows(x,settings,start=int(positions[0]),stop=int(positions[-1]+1))
    return [w for w in candidates if safe[w['window_start']:w['window_stop']].all()]


def validate_core_index(index):
    """Research preparation only; intentionally rejected by old model trainers."""
    if (index.get('schema')!='rehab24_core_index_v1'
            or index.get('class_schema_version')!=3 or tuple(index.get('catalog_ids',[]))!=CATALOG_IDS
            or set(index.get('supported_exercise_ids',[]))!={'E01','E08','E09','E10','E11','E12'}
            or index.get('runtime_activation_allowed') is not False
            or index.get('training_authorized_by_this_index') is not False
            or index.get('exact_repetition_boundaries_verified') is not False
            or index.get('opened_test_arrays')!=0):
        raise ValueError('Invalid research-only core index')
    recordings=index['recordings'];files={r['feature_path']:r for r in recordings}
    if not recordings or len(files)!=len(recordings):raise ValueError('Duplicate/missing recordings')
    roles={};captures={};hashes={}
    for r in recordings:
        if r['partition'] not in {'train','validation'} or r['source_id']!='rehab24':
            raise ValueError('Only REHAB24 train/validation may be opened')
        for store,key in [(roles,r['subject_id']),(captures,r['capture_group_id']),(hashes,r['source_sha256'])]:
            store.setdefault(key,set()).add(r['partition'])
    if any(len(v)>1 for store in [roles,captures,hashes] for v in store.values()):
        raise ValueError('Source subject/camera/content split leakage')
    ids=set();pairs={}
    for b in index['bags']:
        r=files.get(b['feature_path'])
        if b['bag_id'] in ids or not r:raise ValueError('Duplicate/missing reference')
        ids.add(b['bag_id'])
        if any(b[k]!=r[k] for k in ['partition','subject_id','source_path','capture_group_id','exercise_id']):
            raise ValueError('Reference/source mismatch')
        if (b['exercise_id'] not in index['supported_exercise_ids']
                or b['class_index']!=CATALOG_IDS.index(b['exercise_id'])):
            raise ValueError('Wrong exercise class')
        if (b['annotation_unit']!='repetition_core_view' or b['form_target'] not in {0,1}
                or b['source_form'] not in {'correct','incorrect'}
                or b['form_target']!={'correct':0,'incorrect':1}[b['source_form']]):
            raise ValueError('Invalid source repetition label')
        expected=common_core(b['source_first_frame'],b['source_last_frame'],b['native_frames'])
        if b['core']!=expected:raise ValueError('Core differs from raw hypotheses')
        pair=pairs.setdefault(b['physical_rep_id'],(b['partition'],b['form_target'],b['exercise_id']))
        if pair!=(b['partition'],b['form_target'],b['exercise_id']):raise ValueError('Inconsistent synchronized reference')
        if b['core']['status']!='conditional_common_core' and b['windows']:
            raise ValueError('Quarantined reference has windows')
        for w in b['windows']:
            a,z=w['window_start'],w['window_stop']
            if (not 0<=a<z<=r['frames'] or z-a!=index['settings']['window_frames']
                    or 'form_target' in w):raise ValueError('Invalid core window or invented window label')
            if (w['support_velocity_predecessor_min']!=w['support_native_min']-1
                    or not b['core']['core_start']<=w['support_velocity_predecessor_min']
                    < w['support_native_min']<=w['support_native_max']<b['core']['core_stop']):
                raise ValueError('Feature/velocity support crosses conditional core')
    return dict(reference_views=len(ids),physical_repetitions=len(pairs))
