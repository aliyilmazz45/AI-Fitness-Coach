"""Conditional-core research checkpoints cannot activate a frame/live model."""
import json
from pathlib import Path
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer

CORE_IDS=('E01','E08','E09','E10','E11','E12')
OUTPUT_UNIT='conditional_repetition_core_view'


class RepetitionCoreCheckpoint:
    def __init__(self,path,*,allow_research=False):
        if not allow_research:raise ValueError('Conditional-core checkpoint is research only')
        path=Path(path);meta=json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
        if (meta.get('schema')!='conditional_core_checkpoint_v1'
                or meta.get('class_schema_version')!=3 or meta.get('num_exercise_classes')!=13
                or tuple(meta.get('catalog_ids',[]))!=CATALOG_IDS
                or tuple(meta.get('trained_exercise_ids',[]))!=CORE_IDS
                or tuple(meta.get('form_trained_exercise_ids',[]))!=CORE_IDS
                or meta.get('form_output_unit')!=OUTPUT_UNIT
                or meta.get('form_supervision')!='one_source_label_per_conditional_core_view'
                or meta.get('pooling')!='mean_window_latent'
                or meta.get('feature_dim')!=314 or meta.get('feature_schema')!='world_torso_v1'
                or meta.get('coordinate_space')!='world_xyz' or meta.get('source_domain')!='current_rgb_full_world'
                or meta.get('runtime_activation_allowed') is not False
                or meta.get('exact_repetition_boundaries_verified') is not False
                or meta.get('final_test_evaluated') is not False):
            raise ValueError('Invalid conditional-core checkpoint contract')
        if sha256(path)!=meta['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
        import torch
        from ai_fitness_coach.training.bags import TemporalBagNet
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if payload['metadata']!={k:v for k,v in meta.items() if k!='checkpoint_sha256'}:
            raise ValueError('Checkpoint sidecar mismatch')
        self.model=TemporalBagNet(**meta['model_config']);self.model.load_state_dict(payload['state_dict'],strict=True);self.model.eval()
        self.metadata=meta;self.scaler=MaskedStandardizer.from_dict(meta['scaler']);self.torch=torch

    def predict_core(self,windows,*,source_domain,output_unit,known_exercise_index=None):
        if source_domain!=self.metadata['source_domain'] or output_unit!=OUTPUT_UNIT:
            raise ValueError('Unvalidated domain or output unit')
        if known_exercise_index is not None and (isinstance(known_exercise_index,bool)
                or not isinstance(known_exercise_index,(int,np.integer))
                or not 0<=known_exercise_index<13 or CATALOG_IDS[known_exercise_index] not in CORE_IDS):
            raise ValueError('Unsupported manual exercise')
        x=np.asarray(windows,dtype=np.float32)
        if x.ndim!=3 or x.shape[1:]!=(self.metadata['window_frames'],314) or not np.isfinite(x).all():
            raise ValueError('Expected finite conditional-core windows')
        if not len(x):
            return dict(exercise_probabilities=None,form_probabilities=None,research_only=True,output_unit=OUTPUT_UNIT)
        tensor=self.torch.from_numpy(self.scaler.transform(x));owners=self.torch.zeros(len(x),dtype=self.torch.long)
        condition=None if known_exercise_index is None else self.torch.tensor([known_exercise_index])
        with self.torch.inference_mode():
            logits,forms=self.model.forward_bags(tensor,owners,1,condition,chunk_size=128)
            p=logits.softmax(1)[0].numpy();f=forms.softmax(1)[0].numpy()
        selected=int(p.argmax()) if known_exercise_index is None else known_exercise_index
        return dict(exercise_probabilities=p,form_probabilities=f if CATALOG_IDS[selected] in CORE_IDS else None,
                    research_only=True,output_unit=OUTPUT_UNIT)
