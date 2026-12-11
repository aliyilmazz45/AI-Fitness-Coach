"""Independent frozen-model audit. No fit, downloads, camera or closed test."""
import csv
import json
import pickle
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from evaluate_rep_counters import full_pose, match_events, run_counter, score
from ai_fitness_coach.analysis.live_coach import LiveRepCoach, load_counter_settings
from ai_fitness_coach.analysis.live_recognition import WindowRecognizer, LiveRecognizer
from ai_fitness_coach.analysis.rep_signals import exercise_channels
from ai_fitness_coach.analysis.rep_form import FormModelBank
from ai_fitness_coach.analysis.form_sequence import SequenceFormModel, resample_segment
from ai_fitness_coach.analysis.form_features import form_signals

OUT = ROOT / 'results/independent_audit_d81'
OUT.mkdir(parents=True, exist_ok=True)


def metric(y, pred, classes):
    y, pred = np.asarray(y), np.asarray(pred)
    cm = np.array([[int(np.sum((y == a) & (pred == b))) for b in classes] for a in classes])
    diag = cm.diagonal()
    precision = diag / np.maximum(cm.sum(0), 1)
    recall = diag / np.maximum(cm.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    return dict(n=len(y), accuracy=float(np.mean(y == pred)), macro_f1=float(f1.mean()),
                balanced_accuracy=float(recall.mean()), confusion=cm.tolist(),
                per_class={str(c): dict(n=int(cm[i].sum()), recall=float(recall[i]), f1=float(f1[i])) for i, c in enumerate(classes)})


def timing(values):
    x = np.asarray(values) * 1000
    return dict(n=len(x), mean_ms=float(x.mean()), p50_ms=float(np.median(x)),
                p95_ms=float(np.percentile(x, 95)), max_ms=float(x.max()), throughput_fps=float(1000 / x.mean()))


def save(name, data):
    (OUT / (name + '.json')).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def main():
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), no_fit=True, closed_test_used=False)
    model = WindowRecognizer()
    z = np.load(ROOT / 'data/interim/rep_dataset/recognition_windows.npz')
    mask = z['part'] == 'validation'
    X, y, rec = z['X'][mask], z['y'][mask], z['rec'][mask]
    probs = np.array([model.probabilities(x) for x in X])
    pred = probs.argmax(1)
    report['recognition_windows'] = metric(y, pred, list(range(13)))
    accepted = probs.max(1) >= model.accept
    report['recognition_accepted'] = dict(coverage=float(accepted.mean()), **metric(y[accepted], pred[accepted], list(range(13))))
    ids = sorted(set(rec))
    report['recognition_recordings'] = metric([y[rec == r][0] for r in ids], [probs[rec == r].mean(0).argmax() for r in ids], list(range(13)))
    print('Recognition replay:', report['recognition_windows']['accuracy'], flush=True)

    meta = json.loads((ROOT / 'data/interim/rep_dataset/form_units.json').read_text(encoding='utf-8'))['units']
    rows = list(csv.DictReader((ROOT / 'results/rep_form_d80/nested_cv_predictions.csv').open(encoding='utf-8')))
    assert len(meta) == len(rows) and all(a['bag_id'] == b['bag_id'] for a, b in zip(meta, rows))
    seq = np.load(ROOT / 'results/form_sequence_d80/oof_predictions.npz')
    lookup = {int(r): i for i, r in enumerate(seq['unit_row'])}
    truth, predictions, eids = [], [], []
    for i, row in enumerate(rows):
        eid = row['exercise_id']
        p = float(row['p_d80']) if i not in lookup else float(seq['cnn_all_cv' if eid == 'E10' else 'feat_all_cv'][lookup[i]])
        truth.append(int(row['truth'])); predictions.append(int(p >= .5)); eids.append(eid)
    truth, predictions, eids = map(np.asarray, (truth, predictions, eids))
    report['form_oof'] = metric(truth, predictions, [0, 1])
    report['form_per_exercise'] = {e: metric(truth[eids == e], predictions[eids == e], [0, 1]) for e in sorted(set(eids))}
    print('Form OOF replay:', report['form_oof']['accuracy'], flush=True)

    with (ROOT / 'data/interim/rep_dataset/recordings.pkl').open('rb') as f:
        recordings = pickle.load(f)['recordings']
    # This cache contains train/validation only. Reject any unexpected closed-test rows.
    if any(r['partition'] not in ('train', 'validation') for r in recordings):
        raise RuntimeError('Unexpected partition in runtime cache')
    val = [r for r in recordings if r['partition'] == 'validation']
    settings, _ = load_counter_settings(ROOT)
    counters = []
    started = time.perf_counter()
    for r in val:
        if not r.get('reps'):
            continue
        channels = exercise_channels(r['exercise_id'], full_pose(r), visibility_threshold=settings.visibility_threshold)
        events = run_counter(r['exercise_id'], channels, r['times'], settings)
        counters.append(dict(exercise_id=r['exercise_id'], gt=len(r['reps']), pred=len(events),
                             tp=match_events(events, r['reps']), source_path=r['source_path']))
        print('Counter', len(counters), r['exercise_id'], len(events), '/', len(r['reps']), flush=True)
    report['counter_seconds'] = time.perf_counter() - started
    report['counters'] = score(counters)
    save('counter_records', counters)
    old = json.loads((ROOT / 'results/rep_counter_d80/summary.json').read_text(encoding='utf-8'))
    before = {r['source_path']: r for r in old['validation_records']}
    report['counter_matches_previous'] = all((r['pred'], r['gt'], r['tp']) == (before[r['source_path']]['pred'], before[r['source_path']]['gt'], before[r['source_path']]['tp']) for r in counters)

    bank = FormModelBank()
    cnn = SequenceFormModel(ROOT / 'models/rep_form_d79/form_sequence.json')
    # Runtime latency from cached skeletons; this excludes pose extraction and rendering.
    report['skeleton_runtime'] = {}
    report['synthetic_static_checks'] = {}
    for eid in sorted({r['exercise_id'] for r in val}):
        r = next(r for r in val if r['exercise_id'] == eid)
        w = full_pose(r)
        idx = np.where(r['times'] <= r['times'][0] + 20)[0][::2]
        coach = LiveRepCoach(eid, form_bank=bank, sequence_model=cnn)
        recognizer = LiveRecognizer(model)
        times, states = [], Counter()
        for j in idx:
            start = time.perf_counter()
            coach.update(w[j], float(r['times'][j]))
            state = recognizer.update(w[j], float(r['times'][j]))
            times.append(time.perf_counter() - start)
            states[state['label']] += 1
        report['skeleton_runtime'][eid] = dict(**timing(times), labels=dict(states), counted=coach.summary()['total'])
        static = LiveRepCoach(eid, form_bank=bank, sequence_model=cnn)
        static_rec = LiveRecognizer(model)
        # Low visibility with frozen coordinates is a negative sanity check, not real rest GT.
        frozen = w[np.isfinite(w[:, :, :3]).all(axis=(1, 2))][0].copy()
        frozen[:, 3] = .01
        for j in range(300):
            static.update(frozen, j / 15)
            static_rec.update(frozen, j / 15)
        report['synthetic_static_checks'][eid] = dict(count=static.summary()['total'], recognition=static_rec.state['label'])
        print('Runtime', eid, round(np.mean(times)*1000, 3), 'ms', flush=True)
    sample = form_signals(full_pose(next(r for r in val if r['exercise_id'] == 'E10'))[:100])
    corrupt = sample.copy(); corrupt[1:-1] = np.nan
    report['interpolation_probe'] = dict(original_finite_fraction=float(np.isfinite(corrupt).mean()),
        after_interpolation_finite_fraction=float(np.isfinite(resample_segment(corrupt)).mean()),
        note='Synthetic near-total internal dropout; no ground-truth accuracy claim')
    save('audit', report)

    # Fresh RGB -> pose -> coach + automatic recognizer CPU timing; no GUI/rendering.
    import cv2
    from ai_fitness_coach.pose.landmarker import PoseEstimator
    rgb = []
    estimator = PoseEstimator(ROOT / 'models/pose_landmarker_full.task')
    timestamp = 0
    try:
        for eid in ('E01', 'E10', 'E12'):
            r = next((r for r in val if r['exercise_id'] == eid and (ROOT / r['source_path']).is_file()), None)
            if r is None:
                continue
            cap = cv2.VideoCapture(str(ROOT / r['source_path']))
            coach = LiveRepCoach(eid, form_bank=bank, sequence_model=cnn)
            recognizer = LiveRecognizer(model)
            durations, pose_durations, detections = [], [], 0
            for j in range(100):
                start = time.perf_counter()
                ok, frame = cap.read()
                if not ok: break
                frame = cv2.resize(frame, (640, 480))
                pose_start = time.perf_counter()
                image, world = estimator.predict(frame, timestamp)
                pose_time = time.perf_counter() - pose_start
                coach.update(world, timestamp / 1000)
                recognizer.update(world, timestamp / 1000)
                timestamp += 34
                if j >= 10:
                    durations.append(time.perf_counter() - start)
                    pose_durations.append(pose_time)
                    detections += int(world is not None)
            cap.release()
            rgb.append(dict(exercise_id=eid, source=r['source_path'], resolution=[640, 480],
                            pipeline=timing(durations), pose=timing(pose_durations), detected=detections,
                            note='First 10 frames excluded; decode/resize/pose/coach/recognition, no GUI'))
            print('RGB', eid, rgb[-1]['pipeline'], flush=True)
    finally:
        estimator.close()
    report['rgb_runtime'] = rgb
    save('audit', report)


if __name__ == '__main__':
    main()
