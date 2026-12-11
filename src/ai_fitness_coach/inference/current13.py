"""Validated-file loader for conditional 13-class source-unit experiments."""
import json
from pathlib import Path
import numpy as np
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.scaling import MaskedStandardizer


class Current13Checkpoint:
    def __init__(self, path, *, allow_conditional_research=False):
        if not allow_conditional_research:
            raise ValueError('Conditional source-unit model is not a live accepted model')
        path = Path(path)
        meta = json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
        if (meta.get('schema') != 'current13_conditional_checkpoint_v1'
                or meta.get('class_schema_version') != 3 or meta.get('feature_schema') != 'world_torso_v1'
                or tuple(meta.get('catalog_ids', [])) != CATALOG_IDS
                or tuple(meta.get('trained_exercise_ids', [])) != CATALOG_IDS
                or tuple(meta.get('form_trained_exercise_ids', [])) != CATALOG_IDS
                or meta.get('source_domain') != 'current_rgb_full_world'
                or meta.get('output_unit') != 'source_annotation_bag'
                or meta.get('feature_dim') != 314 or meta.get('window_frames') != 40
                or meta.get('runtime_activation_allowed') is not False
                or meta.get('global_person_independence_verified') is not False
                or meta.get('final_test_evaluated') is not False
                or meta.get('rehab24_exact_boundaries_verified') is not False):
            raise ValueError('Invalid conditional model metadata')
        if sha256(path) != meta['checkpoint_sha256']:
            raise ValueError('Checkpoint checksum mismatch')
        import torch
        from ai_fitness_coach.training.bags import TemporalBagNet
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload['metadata'] != {k: v for k, v in meta.items() if k != 'checkpoint_sha256'}:
            raise ValueError('Checkpoint/sidecar metadata mismatch')
        self.model = TemporalBagNet(**meta['model_config'])
        self.model.load_state_dict(payload['state_dict'], strict=True)
        self.model.eval()
        self.scaler = MaskedStandardizer.from_dict(meta['scaler'])
        self.metadata = meta
        self.torch = torch

    def predict_source_unit(self, windows, *, source_domain, exercise_id=None):
        if source_domain != 'current_rgb_full_world':
            raise ValueError('Legacy/pixel coordinates cannot enter current RGB model')
        if exercise_id is not None and exercise_id not in CATALOG_IDS:
            raise ValueError('Unknown manual exercise')
        x = np.asarray(windows, dtype=np.float32)
        if x.ndim != 3 or x.shape[1:] != (40, 314) or not np.isfinite(x).all():
            raise ValueError('Expected finite source-unit windows')
        if not len(x):
            return dict(exercise_probabilities=None, form_probabilities=None, decision='unmeasurable', research_only=True)
        torch = self.torch
        condition = None if exercise_id is None else torch.tensor([CATALOG_IDS.index(exercise_id)])
        with torch.inference_mode():
            logits, forms = self.model.forward_bags(torch.from_numpy(self.scaler.transform(x)),
                torch.zeros(len(x), dtype=torch.long), 1, condition, chunk_size=128)
        return dict(exercise_probabilities=logits.softmax(1)[0].numpy(), form_probabilities=forms.softmax(1)[0].numpy(),
                    decision='conditional_source_unit_prediction', research_only=True,
                    output_unit='source_annotation_bag', runtime_activation_allowed=False)
