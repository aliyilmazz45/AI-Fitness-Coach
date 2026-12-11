"""Duration-aware source-unit form head; independent of frozen recognition."""
import json
from pathlib import Path
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer


class DurationFormCheckpoint:
    def __init__(self, path, *, allow_research=False):
        if not allow_research: raise ValueError('Source-unit form candidate is research only')
        path = Path(path)
        meta = json.loads(path.with_suffix('.metadata.json').read_text())
        if (meta.get('schema') != 'duration_form_checkpoint_v1' or meta.get('window_frames') not in {20, 40}
                or meta.get('feature_schema') != 'world_torso_v1' or meta.get('feature_dim') != 314
                or meta.get('source_domain') != 'current_rgb_full_world'
                or meta.get('runtime_activation_allowed') is not False or meta.get('final_test_evaluated') is not False
                or meta.get('recognizer_weights_changed') is not False or meta.get('class_schema_version') != 3
                or meta.get('output_unit') != 'source_annotation_bag_manual_exercise'
                or not meta.get('trained_exercise_ids') or not set(meta['trained_exercise_ids']) <= set(CATALOG_IDS)
                or set(meta.get('fit_subjects', [])) & set(meta.get('heldout_subjects', []))):
            raise ValueError('Invalid duration form metadata')
        if meta.get('training_scope') == 'all_source_TRAIN_final':
            if tuple(meta['trained_exercise_ids']) != CATALOG_IDS or meta['heldout_subjects']:
                raise ValueError('Final candidate must cover all 13')
        elif meta.get('training_scope') != 'within_source_TRAIN_fold' or not meta['heldout_subjects']:
            raise ValueError('Invalid research fit scope')
        if sha256(path) != meta['checkpoint_sha256']: raise ValueError('Checkpoint changed')
        import torch
        from ai_fitness_coach.training.form_only import FormOnlyBagCNN
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload['metadata'] != {k: v for k, v in meta.items() if k != 'checkpoint_sha256'}: raise ValueError('Sidecar mismatch')
        self.model = FormOnlyBagCNN(**meta['model_config'])
        self.model.load_state_dict(payload['state_dict']); self.model.eval()
        self.metadata = meta; self.scaler = MaskedStandardizer.from_dict(meta['scaler']); self.torch = torch

    def predict_source_unit(self, windows, exercise_id):
        if exercise_id not in self.metadata['trained_exercise_ids']: raise ValueError('Unsupported manual exercise')
        x = np.asarray(windows, dtype=np.float32)
        if x.ndim != 3 or x.shape[1:] != (self.metadata['window_frames'], 314) or not np.isfinite(x).all():
            raise ValueError('Wrong form window shape/dtype')
        if not len(x): return dict(form_probabilities=None, decision='unmeasurable', research_only=True)
        torch = self.torch
        with torch.inference_mode():
            logits = self.model.forward_bags(torch.from_numpy(self.scaler.transform(x)), torch.zeros(len(x), dtype=torch.long),
                                           torch.tensor([CATALOG_IDS.index(exercise_id)]))
        return dict(form_probabilities=logits.softmax(1)[0].numpy(), research_only=True, runtime_activation_allowed=False)
