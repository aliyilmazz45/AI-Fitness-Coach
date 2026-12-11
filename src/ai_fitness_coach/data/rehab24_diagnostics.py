"""Source metadata and TRAIN-only core-view observation diagnostics."""
from collections import Counter,defaultdict
import numpy as np
from ai_fitness_coach.data.form_observation import stable_chain_fractions


def camera_orientation(orientation,camera):
    if camera not in {'camera17','camera18'}:raise ValueError('Unknown source camera')
    if orientation not in {'front','profile','side','half-profile'}:raise ValueError('Unknown source orientation')
    view='side' if orientation=='profile' else orientation
    return view if camera=='camera17' else {'front':'side','side':'front','half-profile':'half-profile'}[view]


def source_side_chain(exercise_id,subtype):
    """Known annotation side is diagnostic context, not a runtime prediction."""
    side={'left leg':'left','right leg':'right','front leg left':'left','front leg right':'right'}.get(subtype)
    if exercise_id not in {'E09','E11'} or side is None:return None
    return dict(measurement_joint_sets={side:[side+'_'+j for j in ['shoulder','hip','knee','ankle']]})


def observation_summary(features,profile,bag,*,minimum_fraction=.8):
    if bag['partition']!='train':raise ValueError('New coordinate diagnosis is TRAIN only')
    fractions,chains=stable_chain_fractions(features,profile,bag['windows'])
    active=source_side_chain(bag['exercise_id'],bag['source_subtype'])
    active_values=stable_chain_fractions(features,active,bag['windows'])[0] if active else None
    return dict(windows=len(fractions),eligible_windows=int((fractions>=minimum_fraction).sum()),
                has_eligible_window=bool((fractions>=minimum_fraction).any()),
                maximum_same_chain_fraction=float(fractions.max()) if len(fractions) else None,
                mean_same_chain_fraction=float(fractions.mean()) if len(fractions) else None,
                selected_chain_counts=dict(Counter(chains)),
                annotated_side_eligible_windows=int((active_values>=minimum_fraction).sum()) if active_values is not None else None,
                annotated_side_has_evidence=bool((active_values>=minimum_fraction).any()) if active_values is not None else None)


def form_errors(rows,prediction_key):
    if not rows:raise ValueError('Cannot summarize empty reference set')
    truth=np.array([int(r['truth_form']) for r in rows]);pred=np.array([int(r[prediction_key]) for r in rows])
    if not np.isin(truth,[0,1]).all() or not np.isin(pred,[0,1,2]).all():raise ValueError('Unknown source label or prediction')
    decided=pred!=2
    return dict(references=len(rows),decisions=int(decided.sum()),correct=int((truth==pred).sum()),
                accuracy=float((truth==pred).mean()),unknown=int((~decided).sum()),
                incorrect_references=int((truth==1).sum()),false_correct=int(((truth==1)&(pred==0)).sum()),
                predicted_correct=int((pred==0).sum()))


def first_source_pairs(rows,exercise_id,camera):
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        if row['partition']!='train':raise ValueError('Visual source selection is TRAIN only')
        if row['exercise_id']==exercise_id and row['source_camera_view']==camera and row['core']['status']=='conditional_common_core':
            key=(row['source_path'],row['source_orientation'],row['source_subtype'])
            groups[key][row['form_target']].append(row)
    choices=[(key,labels) for key,labels in groups.items() if set(labels)=={0,1}]
    if not choices:return None
    _,labels=min(choices,key=lambda value:value[0])
    return tuple(min(labels[label],key=lambda r:(r['source_first_frame'],r['bag_id'])) for label in [0,1])
