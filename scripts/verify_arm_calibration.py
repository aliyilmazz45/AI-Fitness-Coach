"""Check local arm experiment contracts and vector/raw parity on train only."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.arm_calibration import arm_angle_sequence
from ai_fitness_coach.analysis.motion_signals import MotionSignalExtractor


def run():
    def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
    report=read('results/arm_calibration/latest.json')
    raw=MotionSignalExtractor(read('configs/exercises.json')['exercises'])
    errors=[];parity_masks=True;compared=0
    for exercise,result in report['results'].items():
        source=result['train_records'][0]
        if result['subject_roles'][source['subject_id']]!='train':raise ValueError('Parity source is not train')
        world=np.load(ROOT/source['source_path'],mmap_mode='r',allow_pickle=False)
        values,mask,_=arm_angle_sequence(world,exercise,coordinate_space='world_xyz')
        for i in np.linspace(0,len(world)-1,20,dtype=int):
            signal=raw.extract(exercise,world[i],coordinate_space='world_xyz').channels['right']
            parity_masks &= bool(mask[i])==signal.valid
            if signal.valid:
                name='arm_abduction_deg' if exercise=='E10' else 'shoulder_extension_deg'
                errors.append(float(abs(values[i]-signal.values[name])));compared+=1
    profiles=read('configs/counters.json')['profiles']
    if isinstance(profiles,dict):profiles=list(profiles.values())
    results=report['results'].values()
    checks=dict(raw_vector_parity=parity_masks and compared>0 and max(errors)<1e-5,
        all_13_disabled=len(profiles)==13 and all(not p['enabled'] and p['thresholds'] is None for p in profiles),
        test_arrays_unopened=all(v['opened_test_arrays']==0 and not v['test_evaluation_performed'] for v in results),
        unknown_form_only=all(v['form_predictions']=='all_unknown' and all(
            x['counter_summary']['correct']==0 and x['counter_summary']['incorrect']==0
            for x in v['selected']['validation_records']) for v in results),
        record_bookkeeping=all(v['selected']['validation']['tp']+v['selected']['validation']['fn']==v['selected']['validation']['reference_rep_views']
            and v['selected']['validation']['tp']+v['selected']['validation']['fp']==v['selected']['validation']['predicted'] for v in results),
        source_folds_3_1_1=all(sorted(v['subject_roles'].values())==['test','train','train','train','validation'] for v in results))
    extractor=read('results/g6_pose_extraction/latest.json')['extractor']
    for path,key in [('pose/landmarker.py','pose_wrapper_sha256'),('data/pose_cache.py','cache_implementation_sha256')]:
        checks['protected_'+key]=hashlib.sha256((ROOT/'src/ai_fitness_coach'/path).read_bytes()).hexdigest()==extractor[key]
    checks={k:bool(v) for k,v in checks.items()}
    output=dict(checks=checks,all_pass=all(checks.values()),raw_parity_valid_frames=compared,
                max_abs_angle_error_deg=max(errors,default=0),
                report_sha256=hashlib.sha256((ROOT/'results/arm_calibration/latest.json').read_bytes()).hexdigest())
    (ROOT/'results/arm_calibration/verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2))
    return 0 if output['all_pass'] else 1


if __name__=='__main__':raise SystemExit(run())
