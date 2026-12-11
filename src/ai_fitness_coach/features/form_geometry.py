"""Mask-aware video geometry from the unchanged world_torso_v1 features.

Angle phases are within-video quantiles, never annotated repetitions or errors.
"""
import numpy as np
from ai_fitness_coach.features.quality import JOINT_INDEX

ANGLE_NAMES = ['left_elbow','right_elbow','left_knee','right_knee',
               'left_shoulder','right_shoulder','left_hip','right_hip']
CHANNELS = {
    'E01': ['left_knee','right_knee','left_hip','right_hip','left_body_line','right_body_line','trunk_deviation'],
    'E02': ['left_elbow','right_elbow','left_body_line','right_body_line','left_hip','right_hip'],
    'E03': ['left_elbow','right_elbow','left_shoulder','right_shoulder','left_wrist_height','right_wrist_height','trunk_deviation'],
    'E04': ['left_elbow','right_elbow','left_shoulder','right_shoulder','left_wrist_height','right_wrist_height','elbow_asymmetry','wrist_asymmetry','trunk_deviation'],
    'E05': ['left_elbow','right_elbow','left_shoulder','right_shoulder','left_hip','right_hip','trunk_deviation'],
    'E06': ['left_elbow','right_elbow','left_shoulder','right_shoulder','left_wrist_height','right_wrist_height','trunk_deviation'],
    'E07': ['trunk_lateral','trunk_deviation','left_hip','right_hip']
}
STAT_NAMES = ['q10','median','q90','std','span','low_phase_median','high_phase_median']


def _angle(u, v, valid):
    denominator = np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
    good = valid & (denominator>1e-8)
    result = np.full(len(u),np.nan)
    result[good] = np.degrees(np.arccos(np.clip(np.sum(u[good]*v[good],axis=1)/denominator[good],-1,1)))
    return result


def geometry_channels(features):
    x = np.asarray(features)
    if x.ndim!=2 or x.shape[1]!=314 or not np.isfinite(x).all():
        raise ValueError('Expected finite world_torso_v1 feature matrix')
    xyz=x[:,:99].reshape(-1,33,3).astype(float)
    valid=(x[:,132:165]>.5) & (x[:,313:314]>.5)
    result={name:np.where((x[:,305+i]>.5)&(x[:,313]>.5),x[:,297+i]*180,np.nan)
            for i,name in enumerate(ANGLE_NAMES)}
    def at(name): return xyz[:,JOINT_INDEX[name]]
    def observed(names): return valid[:,[JOINT_INDEX[n] for n in names]].all(1)
    for side in ['left','right']:
        s,h,a = [side+'_'+part for part in ['shoulder','hip','ankle']]
        result[side+'_body_line'] = _angle(at(s)-at(h),at(a)-at(h),observed([s,h,a]))
        w=side+'_wrist';up=at(s)-at(h);length=np.linalg.norm(up,axis=1)
        good=observed([s,h,w])&(length>1e-8)
        height=np.full(len(x),np.nan)
        height[good]=np.sum((at(w)[good]-at(s)[good])*up[good],axis=1)/length[good]**2
        result[side+'_wrist_height']=height
    names=['left_shoulder','right_shoulder','left_hip','right_hip','left_knee','right_knee']
    shoulder=(at(names[0])+at(names[1]))/2
    hip=(at(names[2])+at(names[3]))/2
    knee=(at(names[4])+at(names[5]))/2
    torso=shoulder-hip;support=hip-knee;good=observed(names)
    result['trunk_deviation']=_angle(torso,support,good)
    length=np.linalg.norm(support,axis=1)
    up=np.divide(support,length[:,None],out=np.zeros_like(support),where=length[:,None]>1e-8)
    lateral=at('right_hip')-at('left_hip');lateral-=up*np.sum(lateral*up,axis=1)[:,None]
    width=np.linalg.norm(lateral,axis=1)
    right=np.divide(lateral,width[:,None],out=np.zeros_like(lateral),where=width[:,None]>1e-8)
    dx,dy=np.sum(torso*right,axis=1),np.sum(torso*up,axis=1)
    good &= (length>1e-8)&(width>1e-8)&(np.hypot(dx,dy)>1e-8)
    result['trunk_lateral']=np.where(good,np.degrees(np.arctan2(dx,dy)),np.nan)
    result['elbow_asymmetry']=np.abs(result['left_elbow']-result['right_elbow'])
    result['wrist_asymmetry']=np.abs(result['left_wrist_height']-result['right_wrist_height'])
    return result,valid


def summarize_geometry(features, profile, settings):
    if profile['id'] not in CHANNELS: raise ValueError('Unsupported source geometry scope')
    channels,valid=geometry_channels(features)
    frames=len(features)
    sets=profile['measurement_joint_sets']
    complete=[valid[:,[JOINT_INDEX[n] for n in names]].all(1) for names in sets.values()]
    core=np.logical_or.reduce(complete) if complete else np.zeros(frames,bool)
    core_fraction=float(core.mean()) if frames else 0.
    primary_name='knee' if profile['id']=='E01' else 'elbow'
    if profile['id']=='E07': phase=np.abs(channels['trunk_lateral'])
    else:
        candidates=[channels[s+'_'+primary_name] for s in ['left','right']]
        # This is offline geometry context, not online active-side inference.
        phase=max(candidates,key=lambda v:int(np.isfinite(v).sum()))
    finite_phase=np.isfinite(phase)&core
    phase_span=0.;low=np.zeros(frames,bool);high=low.copy()
    if finite_phase.sum()>=settings['minimum_channel_frames']:
        p10,p30,p70,p90=np.quantile(phase[finite_phase],[.1,.3,.7,.9]);phase_span=float(p90-p10)
        if phase_span>=settings['minimum_phase_span_deg']:
            low=finite_phase&(phase<=p30);high=finite_phase&(phase>=p70)
    vector=[];names=[];details={}
    for name in CHANNELS[profile['id']]:
        values=channels[name];mask=np.isfinite(values)&core
        fraction=float(mask.mean()) if frames else 0.
        enough=mask.sum()>=settings['minimum_channel_frames'] and fraction>=settings['minimum_channel_fraction']
        summary=[np.nan]*7
        if enough:
            q10,median,q90=np.quantile(values[mask],[.1,.5,.9])
            summary[:5]=[q10,median,q90,float(values[mask].std()),q90-q10]
            # Ipsilateral phases keep alternating arms from using the opposite arm's timing.
            local_low,local_high=low,high
            if name.startswith(('left_','right_')) and profile['id']=='E03':
                ref=channels[name.split('_')[0]+'_elbow'];p=np.isfinite(ref)&core
                if p.sum()>=settings['minimum_channel_frames']:
                    q=np.quantile(ref[p],[.1,.3,.7,.9])
                    local_low=p&(ref<=q[1]) if q[3]-q[0]>=settings['minimum_phase_span_deg'] else np.zeros(frames,bool)
                    local_high=p&(ref>=q[2]) if q[3]-q[0]>=settings['minimum_phase_span_deg'] else np.zeros(frames,bool)
            for i,part in enumerate([local_low,local_high],5):
                selected=mask&part
                if selected.sum()>=settings['minimum_channel_frames']: summary[i]=float(np.median(values[selected]))
        vector.extend(summary);names.extend(name+'.'+s for s in STAT_NAMES)
        details[name]=dict(observed_fraction=fraction,q10=float(summary[0]) if enough else None,
                           q90=float(summary[2]) if enough else None,
                           unit='torso_lengths' if 'height' in name or name=='wrist_asymmetry' else 'degrees')
    observable=frames>=40 and core_fraction>=settings['minimum_core_fraction'] and np.isfinite(vector).sum()>=7
    return np.asarray(vector,float),dict(core_fraction=core_fraction,observable=bool(observable),
        phase_span_deg=phase_span,feature_names=names,channels=details,
        phase_is_annotated_repetition=False)
