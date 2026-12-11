"""Current-RGB source-unit assembly; conditional research is explicit, never approval."""
from collections import defaultdict
import numpy as np
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.data.bags import quality_windows
from ai_fitness_coach.data.repetition_core import causal_feature_support


def rgb_repetition_windows(features, native_frames, first, last, settings):
    if not isinstance(first, int) or not isinstance(last, int) or not 0 <= first <= last < native_frames:
        raise ValueError('Source RGB repetition bounds out of range')
    grid, support, usable = causal_feature_support(np.arange(native_frames) / 30., target_hz=settings['target_hz'])
    if len(grid) != len(features):
        raise ValueError('Feature grid/native support mismatch')
    # A velocity's predecessor is a source observation too. It cannot cross the rep.
    safe = usable & (support - 1 >= first) & (support <= last)
    positions = np.flatnonzero(safe)
    if not len(positions):
        return []
    candidates = quality_windows(features, settings, start=int(positions[0]), stop=int(positions[-1] + 1))
    return [dict(w, support_native_min=int(support[w['window_start']:w['window_stop']].min()),
                 support_native_max=int(support[w['window_start']:w['window_stop']].max()),
                 support_velocity_predecessor_min=int(support[w['window_start']:w['window_stop']].min() - 1))
            for w in candidates if safe[w['window_start']:w['window_stop']].all()]


def validate_current13(index):
    if (index.get('schema') != 'current13_conditional_bag_index_v1'
            or tuple(index.get('catalog_ids', [])) != CATALOG_IDS
            or index.get('class_schema_version') != 3
            or index.get('source_domain') != 'current_rgb_full_world'
            or index.get('runtime_activation_allowed') is not False
            or index.get('global_person_independence_verified') is not False
            or index.get('test_arrays_opened') != 0
            or index.get('rehab24_exact_boundaries_verified') is not False):
        raise ValueError('Invalid conditional current13 research contract')
    records = index['recordings']
    by_feature = {r['feature_path']: r for r in records}
    if not records or len(by_feature) != len(records):
        raise ValueError('Duplicate/missing source features')
    groups = defaultdict(set)
    for r in records:
        if r['partition'] not in {'train', 'validation'} or r['source_id'] not in {'seven', 'rehab24', 'rehab26'}:
            raise ValueError('No test or unsupported source may enter assembly')
        if r['class_index'] != CATALOG_IDS.index(r['exercise_id']) or r['source_domain'] != 'current_rgb_full_world':
            raise ValueError('Class/domain mismatch')
        for kind in ['subject_id', 'capture_group_id', 'source_sha256']:
            groups[(r['source_id'], kind, r[kind])].add(r['partition'])
    if any(len(v) != 1 for v in groups.values()):
        raise ValueError('Source participant/capture/content split leakage')
    ids = set()
    coverage = defaultdict(set)
    forms = defaultdict(set)
    for b in index['bags']:
        if b['bag_id'] in ids or b['feature_path'] not in by_feature:
            raise ValueError('Duplicate/missing source bag')
        ids.add(b['bag_id'])
        r = by_feature[b['feature_path']]
        if any(b[k] != r[k] for k in ['source_id', 'source_path', 'exercise_id', 'class_index', 'partition', 'subject_id', 'capture_group_id']):
            raise ValueError('Bag/source mismatch')
        expected_unit = {'seven': 'video', 'rehab24': 'repetition_core_view', 'rehab26': 'repetition'}[b['source_id']]
        if b['annotation_unit'] != expected_unit or b['form_target'] not in {0, 1}:
            raise ValueError('Wrong source supervision unit/label')
        for w in b['windows']:
            if (not 0 <= w['window_start'] < w['window_stop'] <= r['frames']
                    or w['window_stop'] - w['window_start'] != index['settings']['window_frames'] or 'form_target' in w):
                raise ValueError('Invalid window or invented frame form label')
            if b['source_id'] == 'rehab26' and not (b['source_first_frame'] <= w['support_velocity_predecessor_min']
                     < w['support_native_min'] <= w['support_native_max'] <= b['source_last_frame']):
                raise ValueError('Source RGB repetition support crossed')
        if b['windows']:
            coverage[b['partition']].add(b['exercise_id'])
            forms[(b['partition'], b['exercise_id'])].add(b['form_target'])
    if any(coverage[p] != set(CATALOG_IDS) for p in ['train', 'validation']):
        raise ValueError('All 13 classes need usable train/validation bags')
    if any(forms[(p, e)] != {0, 1} for p in ['train', 'validation'] for e in CATALOG_IDS):
        raise ValueError('Each class requires both source form labels in train/validation')
    return dict(recordings=len(records), bags=len(ids), usable_bags=sum(bool(b['windows']) for b in index['bags']))
