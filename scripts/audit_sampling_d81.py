"""Recognition sampling-rate sensitivity on six fixed windows per validation recording."""
import json
import pickle
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from evaluate_rep_counters import full_pose
from ai_fitness_coach.analysis.form_features import frame_signals
from ai_fitness_coach.analysis.live_recognition import WindowRecognizer, window_features
from audit_runtime_d81 import metric


def main():
    with (ROOT/'data/interim/rep_dataset/recordings.pkl').open('rb') as f:
        records = [r for r in pickle.load(f)['recordings'] if r['partition']=='validation']
    model = WindowRecognizer()
    ys, preds = [], {1:[],2:[],3:[]}
    for r in records:
        sig = frame_signals(full_pose(r))
        times = r['times']
        if times[-1]-times[0] < 3: continue
        for start in np.linspace(times[0], times[-1]-3,6):
            seg = sig[(times>=start)&(times<start+3)]
            if len(seg)<30: continue
            ys.append(model.classes.index(r['exercise_id']))
            for stride in preds:
                preds[stride].append(int(model.probabilities(window_features(seg[::stride])).argmax()))
    report = dict(no_fit=True,closed_test_used=False,recordings=len(records),
        scope='Six deterministic evenly spaced 3s windows per validation recording, same times, varying frame stride; not original random-window benchmark',
        by_stride={str(s):metric(ys, p, list(range(13))) for s,p in preds.items()})
    p=ROOT/'results/independent_audit_d81/sampling_sensitivity.json'
    p.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print({s:v['accuracy'] for s,v in report['by_stride'].items()})


if __name__=='__main__':main()
