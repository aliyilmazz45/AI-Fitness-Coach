"""Explicit train-only assembly; never an approved full13/person-independent split."""
from collections import defaultdict
from ai_fitness_coach.data.training import CATALOG_IDS


def validate_joint_research(index):
    if (index.get('schema')!='joint13_train_only_index_v1'
            or tuple(index.get('catalog_ids',[]))!=CATALOG_IDS
            or index.get('class_schema_version')!=3
            or any(index.get(k) is not False for k in ['runtime_activation_allowed','person_independence_verified',
                     'domain_equivalence_verified','validation_evaluation_allowed','test_evaluation_allowed','form_training_allowed'])):
        raise ValueError('Only explicit unapproved TRAIN-only research assembly allowed')
    records=index['recordings'];bags=index['bags'];by_path={r['feature_path']:r for r in records}
    if not records or len(by_path)!=len(records) or len(bags)!=len(records):raise ValueError('Expected unique one-bag-per-recording assembly')
    source_domains={'seven':'current_rgb_full_world','rehab24':'current_rgb_full_world','rehab26':'rehab26_legacy_estimated_world'}
    seen=set();covered=set();domains=defaultdict(set)
    for r in records:
        if (r['partition']!='train' or r['source_id'] not in source_domains
                or r['source_domain']!=source_domains[r['source_id']]
                or r['class_index']!=CATALOG_IDS.index(r['exercise_id'])):
            raise ValueError('Invalid TRAIN partition/domain/class')
    for b in bags:
        r=by_path.get(b['feature_path'])
        if not r or b['bag_id'] in seen:raise ValueError('Missing/duplicate source bag')
        seen.add(b['bag_id'])
        if any(b[k]!=r[k] for k in ['source_id','source_path','source_sha256','subject_id','capture_group_id','partition','exercise_id','class_index','source_domain']):
            raise ValueError('Bag/source mismatch')
        if b['form_target']!=-1 or b['annotation_unit']!=('skeleton_recording' if b['source_id']=='rehab26' else 'video'):
            raise ValueError('Recognition-only source recording cannot invent form labels')
        for w in b['windows']:
            a,z=w['window_start'],w['window_stop']
            if not 0<=a<z<=r['frames'] or z-a!=index['settings']['window_frames'] or 'form_target' in w:
                raise ValueError('Invalid source-recording window')
        if b['windows']:covered.add(b['exercise_id']);domains[b['exercise_id']].add(b['source_domain'])
    if covered!=set(CATALOG_IDS):raise ValueError('All13 TRAIN classes require usable windows')
    return {e:sorted(domains[e]) for e in CATALOG_IDS}


def potential_alias_crossings(assignments):
    """Unresolved pairs are possibilities, never assertions of human identity."""
    roles={}
    for r in assignments:
        if r['source_id'] not in {'rehab24','rehab26'}:continue
        key=(r['source_id'],r['group_id']);roles.setdefault(key,set()).add(r['proposed_partition'])
    if any(len(v)!=1 for v in roles.values()):raise ValueError('Source person crosses partitions')
    left=[(k[1],next(iter(v))) for k,v in roles.items() if k[0]=='rehab24']
    right=[(k[1],next(iter(v))) for k,v in roles.items() if k[0]=='rehab26']
    return [dict(rehab24_group=a,rehab26_group=b,rehab24_role=ar,rehab26_role=br,
                 cross_partition_if_same_person=ar!=br,identity_status='unresolved_possible_pair_not_asserted')
            for a,ar in sorted(left) for b,br in sorted(right)]
