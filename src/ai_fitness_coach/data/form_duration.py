"""Duration ablation with unchanged source labels and causal velocity support."""
from collections import defaultdict
from fractions import Fraction
import numpy as np
from ai_fitness_coach.data.bags import quality_windows
from ai_fitness_coach.data.repetition_core import causal_feature_support, core_windows
from ai_fitness_coach.data.current13 import rgb_repetition_windows


def stable_quality_windows(features, settings, *, start=0, stop=None):
    x = np.asarray(features); stop = len(x) if stop is None else stop
    if x.ndim != 2 or x.shape[1] != 314 or not 0 <= start <= stop <= len(x): raise ValueError('Invalid features/range')
    length = settings['window_frames']; stride = settings['stride_frames']
    if length < 2 or stride < 1: raise ValueError('Invalid temporal window')
    norm = Fraction(str(settings['minimum_normalized_fraction']))
    joint = Fraction(str(settings['minimum_mean_joint_fraction']))
    result = []
    for a in range(start, stop - length + 1, stride):
        block = x[a:a + length]
        if not np.isfinite(block).all(): continue
        masks = block[:, 132:165]; valid = block[:, 313]
        if not (((masks == 0) | (masks == 1)).all() and ((valid == 0) | (valid == 1)).all()):
            raise ValueError('Expected exact binary feature masks')
        if (int(np.count_nonzero(valid)) * norm.denominator >= length * norm.numerator
                and int(np.count_nonzero(masks)) * joint.denominator >= length * 33 * joint.numerator):
            result.append(dict(window_start=a, window_stop=a + length))
    return result


def rebuild_windows(bag, record, features, settings):
    if bag['source_id'] == 'seven': return stable_quality_windows(features, settings)
    _, indices, usable = causal_feature_support(np.arange(bag['native_frames']) / 30.)
    if len(indices) != len(features): raise ValueError('Native/feature timeline mismatch')
    if bag['source_id'] == 'rehab24':
        core = bag['core']
        if core['status'] != 'conditional_common_core': return []
        safe = usable & (indices - 1 >= core['core_start']) & (indices < core['core_stop'])
    elif bag['source_id'] == 'rehab26':
        first, last = bag['source_first_frame'], bag['source_last_frame']
        if not 0 <= first <= last < bag['native_frames']: raise ValueError('Invalid source RGB bounds')
        safe = usable & (indices - 1 >= first) & (indices <= last)
    else: raise ValueError('Unsupported source')
    positions = np.flatnonzero(safe)
    if not len(positions): return []
    windows = stable_quality_windows(features, settings, start=int(positions[0]), stop=int(positions[-1] + 1))
    windows = [w for w in windows if safe[w['window_start']:w['window_stop']].all()]
    return [dict(w, support_native_min=int(indices[w['window_start']:w['window_stop']].min()),
                 support_native_max=int(indices[w['window_start']:w['window_stop']].max()),
                 support_velocity_predecessor_min=int(indices[w['window_start']:w['window_stop']].min() - 1)) for w in windows]


def assert_fold(fit, held):
    if not fit or not held or any(b['partition'] != 'train' for b in fit + held):
        raise ValueError('Internal folds require original TRAIN units only')
    if len({b['source_id'] for b in fit + held}) != 1:
        raise ValueError('No cross-source identity assumption in internal folds')
    for key in ['subject_id', 'capture_group_id', 'source_sha256', 'feature_path']:
        if {b[key] for b in fit} & {b[key] for b in held}: raise ValueError('Source-person/camera/content fold leakage')
    for exercise in {b['exercise_id'] for b in fit + held}:
        if {b['form_target'] for b in fit if b['exercise_id'] == exercise and b['windows']} != {0, 1}:
            raise ValueError('Fold TRAIN misses an exercise/form target')


def grouped_folds(rows, seed, count):
    from sklearn.model_selection import StratifiedGroupKFold
    if not rows or any(b['partition'] != 'train' for b in rows): raise ValueError('Original TRAIN rows required')
    groups = np.array([b['subject_id'] for b in rows])
    target = np.array([b['class_index'] * 2 + b['form_target'] for b in rows])
    result = []
    try:
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
        for fit_ids, held_ids in splitter.split(np.zeros(len(rows)), target, groups):
            fit = [rows[i] for i in fit_ids]; held = [rows[i] for i in held_ids]
            assert_fold(fit, held)
            result.append(sorted({b['subject_id'] for b in held}))
        method = 'source_grouped_3fold'
    except ValueError:
        result = [[subject] for subject in sorted(set(groups))]
        for held in result: assert_fold([b for b in rows if b['subject_id'] not in held], [b for b in rows if b['subject_id'] in held])
        method = 'source_grouped_leave_one_person_out_fallback'
    if sorted(s for group in result for s in group) != sorted(set(groups)):
        raise ValueError('Each source TRAIN person must be held out exactly once')
    return result, method


def compare_duration_oof(control, candidate, gate):
    from sklearn.metrics import f1_score
    a = {r['bag_id']: r for r in control}; b = {r['bag_id']: r for r in candidate}
    if a.keys() != b.keys(): raise ValueError('OOF denominators differ')
    if any(any(a[k][field] != b[k][field] for field in ['truth', 'source_id', 'exercise_id']) for k in a):
        raise ValueError('Source labels changed across variants')
    def score(rows): return float(f1_score([r['truth'] for r in rows], [r['prediction'] for r in rows], labels=[0, 1], average='macro', zero_division=0))
    pooled = score(candidate) - score(control)
    sources = sorted({r['source_id'] for r in control}); deltas = []; common_deltas = []; false_correct = [0, 0]
    for source in sources:
        left = [r for r in control if r['source_id'] == source]; right = [b[r['bag_id']] for r in left]
        deltas.append(score(right) - score(left))
        common = [(r, b[r['bag_id']]) for r in left if r['prediction'] != 2 and b[r['bag_id']]['prediction'] != 2]
        if not common: raise ValueError('No common covered references')
        common_deltas.append(score([r for _, r in common]) - score([r for r, _ in common]))
        for i in [0, 1]: false_correct[i] += sum(pair[i]['truth'] == 1 and pair[i]['prediction'] == 0 for pair in common)
    passed = (pooled >= gate['minimum_pooled_macro_f1_gain'] and float(np.mean(deltas)) >= gate['minimum_equal_source_macro_f1_gain']
              and min(common_deltas) >= gate['minimum_common_covered_source_macro_f1_delta']
              and (not gate['common_covered_false_correct_must_not_increase'] or false_correct[1] <= false_correct[0]))
    return dict(candidate_passed=bool(passed), pooled_macro_f1_gain=pooled, equal_source_macro_f1_gain=float(np.mean(deltas)),
                common_covered_source_macro_f1_deltas=dict(zip(sources, common_deltas)),
                common_false_correct_control=false_correct[0], common_false_correct_candidate=false_correct[1],
                selected_variant='form_20' if passed else 'form_40')
