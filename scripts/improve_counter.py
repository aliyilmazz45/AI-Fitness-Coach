"""D83 TRAIN-only counter calibration and held-person routing comparison."""
import argparse,json,pickle,sys,time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from ai_fitness_coach.analysis.form_features import frame_signals
from ai_fitness_coach.analysis.rep_signals import exercise_channels
from ai_fitness_coach.analysis.live_recognition import WindowRecognizer,LiveRecognizer
from ai_fitness_coach.analysis.count_only import AutomaticCounter,RepCoach,load_settings
from evaluate_rep_counters import full_pose,run_counter,match_events,score
BASE_RUN=ROOT/'results/recognition_counter/20261213T055445'


def metric(rows):
    per=score(rows)
    for eid,v in per.items():
        items=[r for r in rows if r['exercise_id']==eid]
        tp=sum(r['tp'] for r in items);pred=sum(r['pred']+r.get('wrong',0) for r in items);gt=sum(r['gt'] for r in items)
        p=tp/max(pred,1);rec=tp/max(gt,1)
        v['system_event_precision']=p;v['system_event_recall']=rec
        v['system_event_F1']=2*p*rec/max(p+rec,1e-15)
    tp=sum(r['tp'] for r in rows);pred=sum(r['pred']+r.get('wrong',0) for r in rows);gt=sum(r['gt'] for r in rows)
    err=np.array([abs(r['pred']-r['gt']) for r in rows]);relative=np.array([abs(r['pred']-r['gt'])/r['gt'] for r in rows])
    p=tp/max(pred,1);rec=tp/gt
    return dict(per_exercise=per,overall=dict(recordings=len(rows),gt=gt,pred=pred,true_positive_events=tp,
        exact=float(np.mean(err==0)),within_one=float(np.mean(err<=1)),MAE=float(err.mean()),
        mean_relative_error=float(relative.mean()),event_precision=p,event_recall=rec,event_F1=2*p*rec/max(p+rec,1e-15),
        wrong_class_counts=sum(r.get('wrong',0) for r in rows)))


def main(out):
    out.mkdir(parents=True,exist_ok=True);(out/'cache').mkdir(exist_ok=True)
    base=load_settings();model=WindowRecognizer()
    with (ROOT/'data/interim/rep_dataset/recordings.pkl').open('rb') as f:records=pickle.load(f)['recordings']
    if any(r['partition'] not in {'train','validation'} for r in records):raise RuntimeError('Closed test present')
    records=[r for r in records if r.get('reps')]
    fold_map=json.loads((out/'fold_map.json').read_text())
    folds={i:WindowRecognizer(out/f'fold_{i}.json') for i in range(3)}
    # Caches contain exact causal states and geometry; no data from the final test.
    for i,r in enumerate(records):
        path=out/'cache'/f'{i}.pkl'
        if path.exists():continue
        world=full_pose(r);valid=np.max(np.nan_to_num(world[:,:,3],nan=0),axis=1)>=.1
        channels={e:exercise_channels(e,world,visibility_threshold=base.visibility_threshold) for e in model.classes}
        for ch in channels.values():
            for k in ch:ch[k]=np.where(valid,ch[k],np.nan)
        sig=frame_signals(world);ext=channels['E13']
        recognizer=LiveRecognizer(folds[fold_map[r['subject_id']]] if r['partition']=='train' else model)
        states=[]
        for j,t in enumerate(r['times']):
            states.append(dict(recognizer.update_sample(sig[j] if valid[j] else None,[float(v[j]) for v in ext.values()] if valid[j] else None,float(t))))
        with path.open('wb') as f:pickle.dump(dict(channels=channels,valid=valid,states=states),f)
        print('CACHE',i+1,'/',len(records),r['partition'],r['exercise_id'],flush=True)

    def cache(i):
        with (out/'cache'/f'{i}.pkl').open('rb') as f:return pickle.load(f)

    settings_grid=[replace(base,amplitude_scale=amp,smoothing_tau_s=tau) for amp in (.5,.75,1.) for tau in (.15,.25,.4)]
    tuning=defaultdict(list)
    for i,r in enumerate(records):
        if r['partition']!='train':continue
        ch=cache(i)['channels'][r['exercise_id']]
        for k,settings in enumerate(settings_grid):
            events=run_counter(r['exercise_id'],ch,r['times'],settings)
            tuning[(r['exercise_id'],k)].append(dict(exercise_id=r['exercise_id'],gt=len(r['reps']),pred=len(events),tp=match_events(events,r['reps'])))
        print('COUNTER CALIBRATION',i+1,flush=True)
    selected={};selection_report={}
    for eid in sorted({r['exercise_id'] for r in records}):
        table=[]
        for k,s in enumerate(settings_grid):
            v=score(tuning[(eid,k)])[eid]
            objective=v['normalized_MAE']+.25*(1-v['event_F1'])
            table.append(dict(index=k,objective=objective,metrics=v,settings=s.__dict__))
        baseline=next(x for x in table if x['settings']==base.__dict__)
        winner=min(table,key=lambda x:x['objective'])
        if baseline['objective']-winner['objective']<.01:winner=baseline
        selected[eid]=settings_grid[winner['index']];selection_report[eid]=dict(winner=winner,baseline=baseline,candidates=table)
    (out/'counter_selection.json').write_text(json.dumps(selection_report,indent=2),encoding='utf-8')

    fake=np.zeros((33,4));fake[:,3]=1
    def automatic(i,hold,settings_by_eid):
        r=records[i];data=cache(i)
        factory=lambda eid:RepCoach(eid,settings_by_eid.get(eid,base),use_tuned=False)
        controller=AutomaticCounter(model,base,coach_factory=factory,recognition_hold_s=hold)
        for j,t in enumerate(r['times']):
            values={eid:{k:(None if not np.isfinite(v[j]) else float(v[j])) for k,v in ch.items()} for eid,ch in data['channels'].items()}
            controller.update(fake if data['valid'][j] else None,float(t),recognition_state=data['states'][j],channel_values=values)
        eid=r['exercise_id'];coach=controller.coaches.get(eid);events=coach.counter.events if coach else []
        counts=controller.summary()['per_exercise']
        return dict(exercise_id=eid,source_path=r['source_path'],gt=len(r['reps']),pred=len(events),tp=match_events(events,r['reps']),wrong=sum(v for k,v in counts.items() if k!=eid))

    route=[]
    for hold in (0.,.5,1.,2.):
        rows=[automatic(i,hold,selected) for i,r in enumerate(records) if r['partition']=='train']
        result=metric(rows)
        obj=float(np.mean([np.mean([(abs(x['pred']-x['gt'])+x['wrong'])/x['gt'] for x in rows if x['exercise_id']==e]) for e in selected]))
        route.append(dict(hold_s=hold,objective=obj,metrics=result))
        print('ROUTING',hold,'TRAIN OOF objective',obj,flush=True)
    best=min(route,key=lambda x:(x['objective'],x['hold_s']))
    (out/'route_selection.json').write_text(json.dumps(dict(selected=best,candidates=route),indent=2),encoding='utf-8')

    baseline_auto=[];candidate_auto=[];baseline_manual=[];candidate_manual=[]
    old=json.loads((BASE_RUN/'counter_evaluation.json').read_text())['automatic_records']
    for i,r in enumerate(records):
        if r['partition']!='validation':continue
        ba=automatic(i,0.,{});ca=automatic(i,best['hold_s'],selected)
        baseline_auto.append(ba);candidate_auto.append(ca)
        ch=cache(i)['channels'][r['exercise_id']]
        for target,settings in [(baseline_manual,base),(candidate_manual,selected[r['exercise_id']])]:
            events=run_counter(r['exercise_id'],ch,r['times'],settings)
            target.append(dict(exercise_id=r['exercise_id'],gt=len(r['reps']),pred=len(events),tp=match_events(events,r['reps'])))
        print('VALIDATION',len(baseline_auto),'/',len(old),r['exercise_id'],'baseline',ba['pred'],'candidate',ca['pred'],flush=True)
    parity=all((a['pred'],a['gt'],a['wrong'])==(b['pred'],b['gt'],b['wrong_exercise_counts']) for a,b in zip(baseline_auto,old)) and len(baseline_auto)==len(old)
    report=dict(closed_test_used=False,train_recognition='3-fold held-person TRAIN models; original full-TRAIN model used on validation',
        baseline_replay_matches_D82=parity,selected_hold_s=best['hold_s'],
        baseline_manual=metric(baseline_manual),candidate_manual=metric(candidate_manual),
        baseline_automatic=metric(baseline_auto),candidate_automatic=metric(candidate_auto),
        baseline_records=baseline_auto,candidate_records=candidate_auto,
        exercise_overrides={e:{k:s.__dict__[k] for k in ('amplitude_scale','smoothing_tau_s')} for e,s in selected.items()})
    b=report['baseline_automatic']['overall'];c=report['candidate_automatic']['overall']
    report['acceptance_passed']=parity and c['mean_relative_error']<=b['mean_relative_error'] and c['event_F1']>=b['event_F1']
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('COMPLETE',json.dumps(dict(parity=parity,accept=report['acceptance_passed'],baseline=b,candidate=c)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
