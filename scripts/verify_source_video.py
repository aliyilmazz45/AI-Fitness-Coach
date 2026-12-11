"""Independent frozen-output replay checks, not a new accuracy experiment."""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.data.pose_cache import sha256


def verify():
    folder=ROOT/'results/source_video/smoke'
    prior=ROOT/'results/form_duration_trial/20261210T205307_6747eb72'
    forms={r['bag_id']:r for r in csv.DictReader((prior/'validation_predictions.csv').open(encoding='utf-8'))}
    rows=list(csv.DictReader((ROOT/'results/current13_form_diagnostics/20261210T203804_109628b2/predictions.csv').open(encoding='utf-8')))
    recognition={r['bag_id']:r for r in rows if r['architecture']=='cnn' and r['partition']=='validation'}
    index=json.loads((ROOT/'results/current13_training/20261210T194145_d0a64d8d/index.json').read_text())
    original={r['bag_id']:r for r in index['bags']}
    n=0;max_delta=0.;evidence={}
    for name in ['seven_E07','rehab24_E10','rehab26_E10','rehab26_E13']:
        path=folder/(name+'.json');s=json.loads(path.read_text());evidence[path.relative_to(ROOT).as_posix()]=sha256(path)
        assert s['partition']=='validation' and not s['test_arrays_opened'] and not s['live_prediction'] and not s['counter_updated'] and s['new_model_fits']==0
        for p in s['predictions']:
            old=forms[p['bag_id']];b=original[p['bag_id']]
            assert p['annotation_unit']==b['annotation_unit']
            assert p['native_start']==b.get('source_first_frame') and p['native_last_inclusive']==b.get('source_last_frame') and p['conditional_core']==b.get('core')
            assert (p['form_label'] or 'unknown')==['correct','incorrect','unknown'][int(old['prediction'])]
            assert (p['predicted_exercise_id']==b['exercise_id'])==(recognition[p['bag_id']]['recognition_correct']=='True')
            if p['form_probabilities'] is not None:
                delta=abs(p['form_probabilities'][1]-float(old['probability_incorrect']));max_delta=max(max_delta,delta);assert delta<1e-6
            n+=1
    for name,status in [('automatic','manual_selection_required'),('manual_mismatch','manual_exercise_mismatch')]:
        s=json.loads((folder/(name+'.json')).read_text());assert s['form_status']==status and s['form_checkpoint'] is None
        assert all(p['form_label'] is None for p in s['predictions'])
    app=json.loads((folder/'app_end_to_end.json').read_text())
    assert not app['errors'] and app['worker_processed_frames']>0 and app['last_source_video_result'] is not None
    assert app['last_source_video_result']['counter_updated'] is False and app['camera_recording'] is False
    report=dict(passed=True,source_units_replayed=n,maximum_probability_difference=max_delta,annotation_boundaries_preserved=True,
        frozen_recognition_correctness_flags_reproduced=True,frozen_manual_form_decisions_reproduced=True,
        automatic_and_wrong_manual_selection_abstain=True,real_Qt_pose_to_source_result_passed=True,
        processed_RGB_frames=app['worker_processed_frames'],runtime_live_acceptance=False,test_arrays_opened=False,new_model_fits=0,evidence_sha256=evidence)
    (folder/'replay_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))


if __name__=='__main__':verify()
