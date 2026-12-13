"""D82 validation: counter alone vs full automatic recognition+counting."""
import argparse
import json
from pathlib import Path
import pickle
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from ai_fitness_coach.analysis.count_only import AutomaticCounter,load_settings
from ai_fitness_coach.analysis.live_recognition import WindowRecognizer
from ai_fitness_coach.analysis.rep_signals import exercise_channels
from evaluate_rep_counters import full_pose,run_counter,match_events,score


def evaluate(out, exercise=None):
    model=WindowRecognizer();settings=load_settings()
    with (ROOT/'data/interim/rep_dataset/recordings.pkl').open('rb') as f:records=pickle.load(f)['recordings']
    if any(r['partition'] not in {'train','validation'} for r in records):raise RuntimeError('Unexpected partition')
    records=[r for r in records if r['partition']=='validation' and r.get('reps')]
    if exercise:records=[r for r in records if r['exercise_id']==exercise]
    manual=[];automatic=[];allframes=0;started=time.perf_counter()
    for n,r in enumerate(records):
        eid=r['exercise_id'];world=full_pose(r);times=r['times']
        channels=exercise_channels(eid,world,visibility_threshold=settings.visibility_threshold)
        tracking_ok=np.max(np.nan_to_num(world[:,:,3],nan=0.0),axis=1)>=0.1
        channels={k:np.where(tracking_ok,v,np.nan) for k,v in channels.items()}
        events=run_counter(eid,channels,times,settings)
        manual.append(dict(exercise_id=eid,gt=len(r['reps']),pred=len(events),tp=match_events(events,r['reps'])))
        controller=AutomaticCounter(model,settings);first=None;recognition_correct=0;recognized=0
        for w,t in zip(world,times):
            result=controller.update(w,float(t));state=result['recognition']
            if state['label']=='recognized':
                recognized+=1
                if state['exercise_id']==eid:
                    recognition_correct+=1
                    if first is None:first=float(t-times[0])
        result=controller.summary();pred=result['per_exercise'].get(eid,0)
        row=dict(exercise_id=eid,gt=len(r['reps']),pred=pred,
                 wrong_exercise_counts=sum(c for e,c in result['per_exercise'].items() if e!=eid),
                 first_correct_detection_s=first,recognized_frame_fraction=recognized/len(times),
                 correct_recognition_frame_fraction=recognition_correct/len(times),
                 per_exercise_counts=result['per_exercise'])
        automatic.append(row);allframes+=len(times)
        print('AUTO',n+1,'/',len(records),eid,pred,'/',row['gt'],'wrong',row['wrong_exercise_counts'],flush=True)
        (out/'automatic_records.partial.json').write_text(json.dumps(automatic,indent=2),encoding='utf-8')
    report=dict(closed_test_used=False,manual=score(manual),automatic=score(automatic),
        automatic_records=automatic,records=len(records),frames=allframes,
        elapsed_s=time.perf_counter()-started,window_s=model.window_s,
        note='Cached validation skeleton replay, not RGB/camera accuracy. Automatic score credits only counts assigned to true exercise; wrong-class counts reported separately. No rep-reference labels for six exercises.')
    (out/'counter_evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--exercise',choices=[f'E{i:02d}' for i in range(1,14)])
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    evaluate(args.out,args.exercise)
