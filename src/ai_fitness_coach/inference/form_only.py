"""Internal TRAIN-group form checkpoint; never a recognizer or live classifier."""
import json
from pathlib import Path
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.features.invariant_form import InvariantFormScaler


class GroupedFormCheckpoint:
    def __init__(self,path,*,allow_research=False):
        if not allow_research:raise ValueError('Internal grouped form research only')
        path=Path(path);meta=json.loads(path.with_suffix('.metadata.json').read_text())
        dimension={'raw_form_cnn':314,'invariant_form_cnn':88}.get(meta.get('variant'))
        if (meta.get('schema')!='train_grouped_form_checkpoint_v1' or dimension is None
                or meta.get('model_config',{}).get('feature_dim')!=dimension
                or meta.get('output_unit')!='conditional_repetition_core_view_manual_exercise'
                or meta.get('runtime_activation_allowed') is not False
                or meta.get('external_validation_evaluated') is not False
                or meta.get('final_test_evaluated') is not False
                or meta.get('source_domain')!='current_rgb_full_world'
                or meta.get('trained_exercise_ids')!=['E01','E08','E09','E10','E11','E12']
                or not isinstance(meta.get('heldout_subject'),str)
                or meta.get('heldout_subject') in meta.get('fit_subjects',[])
                or len(meta.get('fit_subjects',[]))!=6
                or len(set(meta.get('fit_subjects',[])))!=6
                or meta.get('epoch')!=12
                or meta.get('checkpoint_rule')!='fixed_final_epoch_no_heldout_selection'):
            raise ValueError('Invalid grouped research checkpoint')
        if sha256(path)!=meta['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
        import torch
        from ai_fitness_coach.training.form_only import FormOnlyBagCNN
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if payload['metadata']!={k:v for k,v in meta.items() if k!='checkpoint_sha256'}:raise ValueError('Sidecar mismatch')
        self.model=FormOnlyBagCNN(**meta['model_config']);self.model.load_state_dict(payload['state_dict']);self.model.eval();self.metadata=meta
        self.scaler=(MaskedStandardizer.from_dict(meta['scaler']) if dimension==314 else InvariantFormScaler.from_dict(meta['scaler']))
