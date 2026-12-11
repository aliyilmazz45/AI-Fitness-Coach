"""Explicit research-only loader for complete-video frozen-encoder form heads."""
import json
from pathlib import Path
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.bag_statistics import probe_inputs


class FrozenFormProbe:
    def __init__(self, path, *, allow_research=False):
        if not allow_research:
            raise ValueError('Video form probe has no live acceptance')
        path = Path(path)
        meta = json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
        if (meta.get('schema') != 'frozen_encoder_video_form_v1'
                or meta.get('runtime_activation_allowed') is not False
                or meta.get('final_test_evaluated') is not False
                or meta.get('output_unit') != 'complete_source_video'
                or meta.get('class_schema_version') != 3
                or meta.get('variant') not in {'mean_only','mean_std_max'}
                or meta.get('supported_exercise_indices') != list(range(7))
                or meta.get('source_domain') != 'current_rgb_full_world'):
            raise ValueError('Unsupported research form probe contract')
        if sha256(path) != meta['checkpoint_sha256']:
            raise ValueError('Form probe checksum mismatch')
        import torch
        from ai_fitness_coach.training.form_probe import FrozenFormHead
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload['metadata'] != {k:v for k,v in meta.items() if k != 'checkpoint_sha256'}:
            raise ValueError('Form probe sidecar mismatch')
        self.model = FrozenFormHead(**meta['model_config'])
        self.model.load_state_dict(payload['state_dict'], strict=True)
        self.model.eval()
        self.meta, self.torch = meta, torch
        self.embeddings = np.asarray(meta['frozen_exercise_embeddings'], dtype=np.float32)
        if self.embeddings.shape != (13, self.model.embedding_dim) or not np.isfinite(self.embeddings).all():
            raise ValueError('Invalid frozen exercise embeddings')

    def predict_statistics(self, statistics, exercise_indices, *, source_domain, parent_checkpoint_sha256):
        if source_domain != self.meta['source_domain'] or parent_checkpoint_sha256 != self.meta['parent_checkpoint_sha256']:
            raise ValueError('Unvalidated pose domain or frozen encoder')
        ids = np.asarray(exercise_indices)
        x = np.asarray(statistics)
        if (x.ndim != 2 or ids.shape != (len(x),) or not np.issubdtype(ids.dtype, np.integer)
                or not np.isin(ids, self.meta['supported_exercise_indices']).all()):
            raise ValueError('Expected supported known exercise per source video')
        x = probe_inputs(x, self.meta['statistics_scaler'], self.meta['variant'])
        with self.torch.inference_mode():
            logits = self.model(self.torch.from_numpy(x), self.torch.from_numpy(self.embeddings[ids]))
        return logits.softmax(1).numpy()
