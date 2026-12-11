"""Bounded worker benchmark and synthetic failure probes; no fit/camera/test."""
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from evaluate_rep_counters import full_pose, run_counter
from ai_fitness_coach.capture.worker import CaptureWorker
from ai_fitness_coach.analysis.live_coach import load_counter_settings
from ai_fitness_coach.analysis.rep_signals import exercise_channels
from ai_fitness_coach.analysis.form_sequence import resample_segment
from ai_fitness_coach.analysis.form_features import form_signals

OUT = ROOT / 'results/independent_audit_d81'


def main():
    with (ROOT / 'data/interim/rep_dataset/recordings.pkl').open('rb') as f:
        val = [r for r in pickle.load(f)['recordings'] if r['partition'] == 'validation']
    settings, _ = load_counter_settings(ROOT)
    rng = np.random.default_rng(42)
    probes = {}
    for eid in sorted({r['exercise_id'] for r in val}):
        r = next(r for r in val if r['exercise_id'] == eid)
        w = full_pose(r)
        frozen = w[np.isfinite(w[:, :, :3]).all(axis=(1, 2))][0]
        out = {}
        for sd in (.002, .005, .01):
            fake = np.tile(frozen, (900, 1, 1))
            fake[:, :, :3] += rng.normal(0, sd, (900, 33, 3))
            fake[:, :, 3] = .01
            channels = exercise_channels(eid, fake, visibility_threshold=settings.visibility_threshold)
            out[str(sd)] = len(run_counter(eid, channels, np.arange(900)/15, settings))
        probes[eid] = out
    # Deliberately preserve only the first and last finite observation per channel.
    sig = form_signals(full_pose(next(r for r in val if r['exercise_id'] == 'E10'))[:300])
    sparse = np.full_like(sig, np.nan)
    for c in range(sig.shape[1]):
        good = np.flatnonzero(np.isfinite(sig[:, c]))
        if len(good) >= 2:
            sparse[good[[0, -1]], c] = sig[good[[0, -1]], c]
    report = dict(no_fit=True, closed_test_used=False, synthetic_jitter_false_counts=probes,
                  jitter_note='60 s, 15 Hz, independent per-joint Gaussian xyz jitter in metres, visibility .01; synthetic stress, not measured real rest accuracy',
                  sparse_interpolation=dict(input_finite_fraction=float(np.isfinite(sparse).mean()),
                      output_finite_fraction=float(np.isfinite(resample_segment(sparse)).mean())))
    print('Probes', json.dumps(report), flush=True)
    r = next(r for r in val if r['exercise_id'] == 'E10' and (ROOT/r['source_path']).is_file())
    clip = OUT / 'worker_benchmark_clip.avi'
    cap = cv2.VideoCapture(str(ROOT/r['source_path']))
    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'MJPG'), fps, (640,480))
    if not writer.isOpened(): raise RuntimeError('Cannot create bounded benchmark clip')
    for j in range(180):
        ok, frame = cap.read()
        if not ok: break
        writer.write(cv2.resize(frame,(640,480)))
    writer.release();cap.release()
    report['worker'] = {}
    for mode in (0,1,2):
        worker = CaptureWorker(str(clip), ROOT/'models/pose_landmarker_full.task')
        worker.set_analysis_context(mode, 'E10')
        worker.run()
        report['worker'][str(mode)] = dict(performance=worker.performance,
            summary=str(worker.final_analysis.notice) if worker.final_analysis else None)
        print('WORKER', mode, json.dumps(worker.performance), flush=True)
    report['worker_note'] = 'Actual CaptureWorker including WorldFeatureEncoder/AnalysisSession, finite RGB validation clip, manual/auto/posture, no GUI render, no camera or form accuracy claim'
    (OUT/'worker_and_probes.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__ == '__main__': main()
