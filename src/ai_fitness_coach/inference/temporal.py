"""Checkpoint compatibility gates. No PyTorch import before scope approval."""
import hashlib,json
from pathlib import Path
import numpy as np
from ai_fitness_coach.data.training import require_full_runtime_checkpoint,CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer


class TemporalCheckpoint:
    def __init__(self,path,*,allow_incomplete_research=False):
        self.path=Path(path);sidecar=self.path.with_suffix('.metadata.json')
        metadata=json.loads(sidecar.read_text(encoding='utf-8'))
        if not allow_incomplete_research:require_full_runtime_checkpoint(metadata)
        if (metadata.get('schema')!='temporal_checkpoint_v1' or metadata.get('class_schema_version')!=3
                or metadata.get('coordinate_space')!='world_xyz' or metadata['feature_schema']!='world_torso_v1' or metadata['feature_dim']!=314
                or metadata['num_exercise_classes']!=13 or tuple(metadata['catalog_ids'])!=CATALOG_IDS):
            raise ValueError('Checkpoint catalog or feature schema mismatch')
        digest=hashlib.sha256()
        with self.path.open('rb') as stream:
            for block in iter(lambda:stream.read(2**20),b''):digest.update(block)
        if digest.hexdigest()!=metadata['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
        import torch
        from ai_fitness_coach.training.models import TemporalExerciseNet
        payload=torch.load(self.path,map_location='cpu',weights_only=True)
        expected={k:v for k,v in metadata.items() if k!='checkpoint_sha256'}
        if payload['metadata']!=expected:raise ValueError('Checkpoint and sidecar disagree')
        self.model=TemporalExerciseNet(**metadata['model_config'])
        self.model.load_state_dict(payload['state_dict'],strict=True);self.model.eval()
        self.scaler=MaskedStandardizer.from_dict(metadata['scaler'])
        self.metadata=metadata;self.torch=torch

    def predict(self,window,*,source_domain,known_exercise_index=None):
        if source_domain!=self.metadata['source_domain']:raise ValueError('Pose extraction domain is unvalidated')
        x=np.asarray(window,dtype=np.float32)
        if x.shape!=(self.metadata['window_frames'],314):raise ValueError('Window shape mismatch')
        if known_exercise_index is not None and not 0<=known_exercise_index<13:raise ValueError('Invalid exercise index')
        if known_exercise_index is not None and CATALOG_IDS[known_exercise_index] not in self.metadata.get('form_trained_exercise_ids',[]):
            raise ValueError('The selected exercise has no trained form coverage in this checkpoint')
        tensor=self.torch.from_numpy(self.scaler.transform(x)[None])
        condition=None if known_exercise_index is None else self.torch.tensor([known_exercise_index])
        with self.torch.inference_mode():
            logits,form=self.model(tensor,condition)
            probabilities=logits.softmax(dim=1)[0].numpy();form_probabilities=form.softmax(dim=1)[0].numpy()
        exercise_supported=CATALOG_IDS[int(np.argmax(probabilities))] in self.metadata['trained_exercise_ids']
        form_exercise=int(np.argmax(probabilities)) if known_exercise_index is None else known_exercise_index
        form_supported=CATALOG_IDS[form_exercise] in self.metadata.get('form_trained_exercise_ids',[])
        return dict(exercise_probabilities=probabilities,form_probabilities=form_probabilities if form_supported else None,
                    exercise_supported=exercise_supported,form_supported=form_supported,
                    form_condition='predicted_exercise' if condition is None else 'known_manual_exercise',
                    research_only=self.metadata['runtime_activation_allowed'] is False)
