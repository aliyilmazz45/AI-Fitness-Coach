"""Research-only complete-video observation-aware form checkpoint loader."""
from pathlib import Path
import json
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer


class ObservedFormCheckpoint:
    def __init__(self,path,*,allow_research=False):
        if not allow_research:raise ValueError('Observation bag model has no full-13/live acceptance')
        path=Path(path);meta=json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
        if (meta.get('schema')!='observed_form_bag_checkpoint_v1' or meta.get('class_schema_version')!=3
                or tuple(meta.get('catalog_ids',[]))!=CATALOG_IDS or meta.get('num_exercise_classes')!=13
                or meta.get('feature_dim')!=314 or meta.get('feature_schema')!='world_torso_v1'
                or meta.get('coordinate_space')!='world_xyz' or meta.get('source_domain')!='current_rgb_full_world'
                or meta.get('variant') not in {'control_all_windows','observed_form_windows'}
                or meta.get('output_unit')!='complete_source_video' or meta.get('runtime_activation_allowed') is not False
                or meta.get('final_test_evaluated') is not False):
            raise ValueError('Unsupported observed-form research checkpoint')
        if sha256(path)!=meta['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
        import torch
        from ai_fitness_coach.training.observed_form import ObservedFormBagNet
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if payload['metadata']!={k:v for k,v in meta.items() if k!='checkpoint_sha256'}:raise ValueError('Checkpoint sidecar mismatch')
        self.model=ObservedFormBagNet(**meta['model_config']);self.model.load_state_dict(payload['state_dict'],strict=True)
        self.model.eval();self.meta=meta;self.scaler=MaskedStandardizer.from_dict(meta['scaler']);self.torch=torch

    def predict_bag(self,windows,window_masks,*,source_domain,known_exercise_index=None):
        if source_domain!=self.meta['source_domain']:raise ValueError('Unvalidated pose domain')
        x=np.asarray(windows,dtype=np.float32);mask=np.asarray(window_masks)
        if x.ndim!=3 or x.shape[1:]!=(self.meta['window_frames'],314) or not len(x):raise ValueError('Invalid source windows')
        if mask.shape!=(len(x),13) or mask.dtype!=bool:raise ValueError('Explicit boolean observation profiles required')
        if known_exercise_index is not None:
            if not 0<=known_exercise_index<13 or CATALOG_IDS[known_exercise_index] not in self.meta['form_trained_exercise_ids']:
                raise ValueError('Untrained manual form exercise')
        owners=self.torch.zeros(len(x),dtype=self.torch.long)
        ids=None if known_exercise_index is None else self.torch.tensor([known_exercise_index])
        actual=None if self.meta['variant']=='control_all_windows' else self.torch.from_numpy(mask)
        with self.torch.inference_mode():
            logits,forms,available=self.model.forward_observed(self.torch.from_numpy(self.scaler.transform(x)),owners,1,actual,ids,chunk_size=128)
        selected=int(logits.argmax(1)) if ids is None else known_exercise_index
        supported=CATALOG_IDS[selected] in self.meta['form_trained_exercise_ids']
        return dict(exercise_probabilities=logits.softmax(1)[0].numpy(),
                    form_probabilities= forms.softmax(1)[0].numpy() if available[0] and supported else None,
                    form_available=bool(available[0]) and supported,research_only=True,output_unit='complete_source_video')
