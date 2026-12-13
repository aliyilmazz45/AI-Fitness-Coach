"""Component-wise validation gates after heterogeneous TRAIN-only proposals."""
import argparse,json,pickle,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from ai_fitness_coach.analysis.count_only import AutomaticCounter,RepCoach,load_settings
from ai_fitness_coach.analysis.live_recognition import WindowRecognizer
from evaluate_rep_counters import match_events
from improve_counter import metric


def main(out):
    base=load_settings();model=WindowRecognizer();summary=json.loads((out/'summary.json').read_text())
    selection=json.loads((out/'counter_selection.json').read_text());route=json.loads((out/'route_selection.json').read_text())['candidates']
    holds={}
    for eid in selection:
        candidates=[]
        for c in route:
            v=c['metrics']['per_exercise'][eid]
            candidates.append((v['normalized_MAE']+.25*(1-v['system_event_F1']),c['hold_s']))
        winner=min(candidates);baseline=next(x for x in candidates if x[1]==0)
        holds[eid]=winner[1] if baseline[0]-winner[0]>=.01 else 0.
    settings={e:replace(base,**summary['exercise_overrides'][e]) for e in selection}
    with (ROOT/'data/interim/rep_dataset/recordings.pkl').open('rb') as f:records=pickle.load(f)['recordings']
    records=[r for r in records if r.get('reps')]
    fake=np.zeros((33,4));fake[:,3]=1
    def replay(settings,holds):
        rows=[]
        for i,r in enumerate(records):
            if r['partition']!='validation':continue
            with (out/'cache'/f'{i}.pkl').open('rb') as f:data=pickle.load(f)
            controller=AutomaticCounter(model,base,recognition_hold_s=0.,recognition_hold_by_exercise=holds,
                coach_factory=lambda e:RepCoach(e,settings.get(e,base),use_tuned=False))
            for j,t in enumerate(r['times']):
                values={e:{k:(float(v[j]) if np.isfinite(v[j]) else None) for k,v in ch.items()} for e,ch in data['channels'].items()}
                controller.update(fake if data['valid'][j] else None,float(t),recognition_state=data['states'][j],channel_values=values)
            coach=controller.coaches.get(r['exercise_id']);events=coach.counter.events if coach else []
            counts=controller.summary()['per_exercise']
            rows.append(dict(exercise_id=r['exercise_id'],source_path=r['source_path'],gt=len(r['reps']),pred=len(events),tp=match_events(events,r['reps']),wrong=sum(v for k,v in counts.items() if k!=r['exercise_id'])))
            print('PROFILE REPLAY',len(rows),r['exercise_id'],len(events),'/',len(r['reps']),flush=True)
        return rows
    proposed_rows=replay(settings,holds);proposed=metric(proposed_rows)
    baseline=summary['baseline_automatic'];accepted=[]
    for e,v in proposed['per_exercise'].items():
        b=baseline['per_exercise'][e]
        if v['normalized_MAE']<=b['normalized_MAE'] and v['system_event_F1']>=b['system_event_F1']:
            accepted.append(e)
    accepted_settings={e:settings[e] for e in accepted}
    accepted_holds={e:holds[e] for e in accepted}
    final_rows=replay(accepted_settings,accepted_holds);final=metric(final_rows)
    b=baseline['overall'];v=final['overall']
    deploy=bool(summary['baseline_replay_matches_D82'] and v['mean_relative_error']<=b['mean_relative_error'] and v['event_F1']>=b['event_F1'])
    overrides={e:{k:s.__dict__[k] for k in ('amplitude_scale','smoothing_tau_s')} for e,s in accepted_settings.items()
               if s!=base}
    config=dict(schema='counter_tuning_d83_v1',enabled=deploy,exercise_overrides=overrides,
                selection='TRAIN person-held-out routing and TRAIN count calibration; per-profile validation deployment gate',
                closed_test_used=False,validation_used_for_acceptance=True)
    report=dict(deployment_approved=deploy,baseline=baseline,proposed=proposed,final=final,
                accepted_profiles=accepted,rejected_profiles=sorted(set(selection)-set(accepted)),
                proposed_holds=holds,active_holds={e:h for e,h in accepted_holds.items() if h},
                config=config,final_records=final_rows,validation_used_for_acceptance=True,
                note='Development validation after component acceptance, not untouched test accuracy')
    (out/'profile_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('PROFILE COMPLETE',json.dumps(dict(deploy=deploy,accepted=accepted,baseline=b,final=v,holds=report['active_holds'],overrides=overrides)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
