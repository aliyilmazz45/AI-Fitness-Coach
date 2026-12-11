"""Research-only source-unit inference; never substitute for a live window model."""
import json
from pathlib import Path
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer


class TemporalBagCheckpoint:
    def __init__(self,path,*,allow_incomplete_research=False):
        if not allow_incomplete_research:raise ValueError('Bag model is research only; full-13 live acceptance is pending')
        path=Path(path);meta=json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
        if (meta.get('schema')!='temporal_bag_checkpoint_v1' or meta.get('class_schema_version')!=3
                or tuple(meta.get('catalog_ids',[]))!=CATALOG_IDS or meta.get('num_exercise_classes')!=13
                or meta.get('pooling')!='mean_window_latent' or meta.get('feature_dim')!=314
                or meta.get('coordinate_space')!='world_xyz' or meta.get('feature_schema')!='world_torso_v1'
                or meta.get('runtime_activation_allowed') is not False):raise ValueError('Unsupported bag checkpoint contract')
        if sha256(path)!=meta['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
        import torch
        from ai_fitness_coach.training.bags import TemporalBagNet
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if payload['metadata']!={k:v for k,v in meta.items() if k!='checkpoint_sha256'}:raise ValueError('Sidecar mismatch')
        self.model=TemporalBagNet(**meta['model_config']);self.model.load_state_dict(payload['state_dict'],strict=True);self.model.eval()
        self.metadata=meta;self.scaler=MaskedStandardizer.from_dict(meta['scaler']);self.torch=torch

    def predict_bag(self,windows,*,source_domain,known_exercise_index=None):
        if source_domain!=self.metadata['source_domain']:raise ValueError('Unvalidated pose domain')
        x=np.asarray(windows,dtype=np.float32)
        if x.ndim!=3 or x.shape[1:]!=(self.metadata['window_frames'],314) or not len(x):raise ValueError('Expected nonempty source-unit windows')
        if known_exercise_index is not None:
            if not 0<=known_exercise_index<13 or CATALOG_IDS[known_exercise_index] not in self.metadata['form_trained_exercise_ids']:
                raise ValueError('Untrained manual exercise')
        tensor=self.torch.from_numpy(self.scaler.transform(x));owners=self.torch.zeros(len(x),dtype=self.torch.long)
        condition=None if known_exercise_index is None else self.torch.tensor([known_exercise_index])
        with self.torch.inference_mode():
            logits,forms=self.model.forward_bags(tensor,owners,1,condition,chunk_size=128)
            p=logits.softmax(1)[0].numpy();f=forms.softmax(1)[0].numpy()
        selected=int(p.argmax()) if known_exercise_index is None else known_exercise_index
        return dict(exercise_probabilities=p,form_probabilities=f if CATALOG_IDS[selected] in self.metadata['form_trained_exercise_ids'] else None,
                    research_only=True,output_unit='complete_source_video_or_repetition_view')
