"""Vectorized count-only geometry on verified normalized world feature caches.

Angles and body-relative projections are translation/scale invariant. Image
framing and active-side recognition are not inferred by this offline adapter.
"""
import numpy as np
from ai_fitness_coach.features.quality import JOINT_INDEX as J
from ai_fitness_coach.analysis.repetitions import CycleCounter,CycleSettings


def _angle(a,b,c):
    u,v=a-b,c-b;den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
    return np.degrees(np.arccos(np.clip(np.sum(u*v,axis=1)/np.maximum(den,1e-12),-1,1))),den>1e-8


def _unit(v):
    n=np.linalg.norm(v,axis=1);return v/np.maximum(n[:,None],1e-12),n>1e-8


def component_sequences(features,profile,*,active_side=None):
    x=np.asarray(features)
    if x.ndim!=2 or x.shape[1]!=314 or not np.isfinite(x).all():raise ValueError('Expected finite world_torso_v1 features')
    if not np.isin(x[:,132:165],[0,1]).all() or not np.isin(x[:,313],[0,1]).all():raise ValueError('Expected binary masks')
    xyz=x[:,:99].reshape(-1,33,3).astype(float);mask=x[:,132:165].astype(bool)&x[:,313,None].astype(bool)
    eid=profile['id'];n=len(x)
    if eid=='E03':routes={'left':'left','right':'right'}
    elif eid in {'E09','E11'}:
        if active_side not in {'left','right'}:return {},'source_active_side_unresolved'
        routes={active_side:active_side}
    elif eid in {'E10','E13'}:routes={'right':'right'}
    elif profile['visibility_policy']=='single_reliable_side':routes={'left':'left','right':'right'}
    else:routes={'motion':None}
    output={}
    for channel,side in routes.items():
        names=profile['measurement_joint_sets'][side if side in profile['measurement_joint_sets'] else 'bilateral' if 'bilateral' in profile['measurement_joint_sets'] else 'right']
        valid=mask[:,[J[name] for name in names]].all(axis=1)
        def p(name):return xyz[:,J[name]]
        values={}
        if eid in {'E01','E09'}:
            a,ok=_angle(p(side+'_hip'),p(side+'_knee'),p(side+'_ankle'));values['phase']=a;valid &= ok
        elif eid in {'E02','E03','E05','E06','E08'}:
            a,ok=_angle(p(side+'_shoulder'),p(side+'_elbow'),p(side+'_wrist'));values['phase']=a;valid &= ok
        elif eid=='E07':
            hip=(p('left_hip')+p('right_hip'))/2;shoulder=(p('left_shoulder')+p('right_shoulder'))/2
            up,ok=_unit(hip-(p('left_knee')+p('right_knee'))/2)
            pelvis=p('right_hip')-p('left_hip');right,ok2=_unit(pelvis-up*np.sum(pelvis*up,axis=1)[:,None]);trunk=shoulder-hip
            xx=np.sum(trunk*right,axis=1);yy=np.sum(trunk*up,axis=1)
            values['phase']=np.abs(np.degrees(np.arctan2(xx,yy)));valid &= ok&ok2&(np.hypot(xx,yy)>1e-8)
        else:
            hip=(p('left_hip')+p('right_hip'))/2
            torso=(p(side+'_shoulder')-p(side+'_hip') if side else (p('left_shoulder')+p('right_shoulder'))/2-hip)
            length=np.linalg.norm(torso,axis=1);up,ok=_unit(torso)
            pelvis=p('right_hip')-p('left_hip');right,ok2=_unit(pelvis-up*np.sum(pelvis*up,axis=1)[:,None]);back,ok3=_unit(np.cross(right,up))
            valid &= ok&ok2&ok3&mask[:,[23,24]].all(axis=1)
            if eid in {'E04','E12'}:
                for arm in ['left','right']:
                    a,ok4=_angle(p(arm+'_shoulder'),p(arm+'_elbow'),p(arm+'_wrist'));valid &= ok4
                    values[arm+'_elbow_deg']=a
                    values[arm+'_wrist_height']=np.sum((p(arm+'_wrist')-p(arm+'_shoulder'))*up,axis=1)/np.maximum(length,1e-12)
            else:
                joint,origin=('knee','hip') if eid=='E11' else ('elbow','shoulder')
                vector=p(side+'_'+joint)-p(side+'_'+origin);axis=back if eid=='E13' else right if side=='right' else -right
                xx=np.sum(vector*axis,axis=1);yy=np.sum(vector*(-up),axis=1)
                values['phase']=np.degrees(np.arctan2(xx,yy));valid &= np.hypot(xx,yy)>1e-8
        output[channel]=dict(values=values,valid=valid)
    return output,'world_only_not_image_framing'


def fit_ranges(training_rows,exercise_id):
    if not training_rows or any(r['partition']!='train' for r in training_rows):raise ValueError('Fit count ranges on TRAIN only')
    cells={}
    for row in training_rows:
        for signal in row['components'].values():
            for name,values in signal['values'].items():
                observed=values[signal['valid']]
                if len(observed)<20:continue
                cells.setdefault(name,[]).append(np.quantile(observed,[.1,.9]))
    if not cells:return None
    direction=1 if exercise_id in {'E04','E07','E10','E11','E13'} else -1
    result={}
    for name,samples in cells.items():
        low,high=np.median(samples,axis=0)
        minimum=.05 if name.endswith('height') else 3.
        if high-low<minimum:return None
        result[name]=dict(baseline=float(low if direction==1 else high),target=float(high if direction==1 else low))
    return result


def replay_components(components,ranges,*,fps=20.,single_side=False,compound=False):
    if not ranges:return dict(total=None,reason='insufficient_TRAIN_range',events=[],coverage=0.)
    settings=CycleSettings(.2,.8,1)
    engines={c:CycleCounter(settings,side=c,event_prefix=c) for c in components}
    if not engines:return dict(total=None,reason='source_active_side_unresolved',events=[],coverage=0.)
    n=len(next(iter(components.values()))['valid']);selected=None;events=[];observed=0
    for i in range(n):
        available=[c for c,s in components.items() if s['valid'][i]]
        previous=selected
        if single_side:selected=selected if selected in available else (available[0] if available else None)
        for c,s in components.items():
            valid=bool(s['valid'][i] and (not single_side or selected==c));progress=[]
            if valid:
                for name,cal in ranges.items():
                    if name not in s['values']:valid=False;break
                    progress.append((s['values'][name][i]-cal['baseline'])/(cal['target']-cal['baseline']))
            phase=(0. if all(p<=.2 for p in progress) else 1. if all(p>=.8 for p in progress) else .5) if compound else progress[0] if progress else None
            e=engines[c].update(phase if valid else None,i/fps,reset_measurements=single_side and previous is not None and selected!=previous)
            if e is not None:events.append(e)
        observed+=bool(available)
    return dict(total=len(events),events=[dict(started_s=e.started_s,completed_s=e.completed_s,side=e.side,form=e.form) for e in events],
                coverage=observed/n if n else 0.,reason='continuous_world_only_replay',
                summary=dict(correct=0,incorrect=0,unknown=len(events)))
