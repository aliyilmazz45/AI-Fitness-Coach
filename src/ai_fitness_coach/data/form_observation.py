"""Window observation evidence, separate from recognition and form labels."""
import numpy as np
from ai_fitness_coach.features.quality import JOINT_INDEX


def stable_chain_fractions(features, profile, windows):
    x=np.asarray(features)
    if x.ndim!=2 or x.shape[1]!=314 or not np.isfinite(x).all():
        raise ValueError('Expected finite world_torso_v1 features')
    valid=(x[:,132:165]>.5)&(x[:,313:314]>.5)
    chains={name:valid[:,[JOINT_INDEX[n] for n in names]].all(1)
            for name,names in profile['measurement_joint_sets'].items()}
    if not chains:raise ValueError('At least one complete chain required')
    prefixes={name:np.r_[0,np.cumsum(mask,dtype=np.int64)] for name,mask in chains.items()}
    fractions=[];selected=[]
    for window in windows:
        a,b=window['window_start'],window['window_stop']
        if not isinstance(a,int) or not isinstance(b,int) or not 0<=a<b<=len(x):
            raise ValueError('Window outside source feature recording')
        scores={name:float((prefix[b]-prefix[a])/(b-a)) for name,prefix in prefixes.items()}
        name=max(scores,key=scores.get);fractions.append(scores[name]);selected.append(name)
    return np.asarray(fractions,float),selected
