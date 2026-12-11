"""Train-only mixed-domain prototype: no form output and no live acceptance."""
import json
from pathlib import Path
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer


class JointResearchCheckpoint:
    def __init__(self,path,*,allow_research=False):
        if not allow_research:raise ValueError('Unvalidated joint prototype is research only')
        path=Path(path);meta=json.loads(path.with_suffix('.metadata.json').read_text())
        if (meta.get('schema')!='joint13_train_only_checkpoint_v1' or tuple(meta.get('catalog_ids',[]))!=CATALOG_IDS
                or tuple(meta.get('trained_exercise_ids',[]))!=CATALOG_IDS or meta.get('form_trained_exercise_ids')!=[]
                or meta.get('class_schema_version')!=3 or meta.get('feature_dim')!=314
                or meta.get('coordinate_space')!='world_xyz' or meta.get('feature_schema')!='world_torso_v1'
                or set(meta.get('training_domains_by_exercise',{}))!=set(CATALOG_IDS)
                or meta.get('output_unit')!='source_recording_recognition_only'
                or any(meta.get(k) is not False for k in ['runtime_activation_allowed','person_independence_verified','domain_equivalence_verified','validation_evaluated','final_test_evaluated'])):
            raise ValueError('Invalid unapproved mixed-domain checkpoint')
        if any(not v or not set(v)<={'current_rgb_full_world','rehab26_legacy_estimated_world'} for v in meta['training_domains_by_exercise'].values()):
            raise ValueError('Invalid class/domain coverage')
        if sha256(path)!=meta['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch')
        import torch
        from ai_fitness_coach.training.bags import TemporalBagNet
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if payload['metadata']!={k:v for k,v in meta.items() if k!='checkpoint_sha256'}:raise ValueError('Sidecar mismatch')
        self.model=TemporalBagNet(**meta['model_config']);self.model.load_state_dict(payload['state_dict']);self.model.eval()
        self.scaler=MaskedStandardizer.from_dict(meta['scaler']);self.metadata=meta;self.torch=torch

    def predict_recording(self,windows,*,source_domain):
        if source_domain not in {'current_rgb_full_world','rehab26_legacy_estimated_world'}:raise ValueError('Unsupported source domain')
        x=np.asarray(windows,dtype=np.float32)
        if x.ndim!=3 or x.shape[1:]!=(40,314) or not np.isfinite(x).all():raise ValueError('Expected finite source-recording windows')
        if not len(x):return dict(exercise_probabilities=None,form_probabilities=None,research_only=True,decision='unknown')
        tensor=self.torch.from_numpy(self.scaler.transform(x));owners=self.torch.zeros(len(x),dtype=self.torch.long)
        with self.torch.inference_mode():logits,_=self.model.forward_bags(tensor,owners,1,chunk_size=128)
        p=logits.softmax(1)[0].numpy();exercise=CATALOG_IDS[int(p.argmax())]
        return dict(exercise_probabilities=p,form_probabilities=None,research_only=True,decision='unvalidated_research_prediction',
                    predicted_class_has_training_domain=source_domain in self.metadata['training_domains_by_exercise'][exercise])
