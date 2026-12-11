"""Audit role isolation and mask denominators on explicit synthetic features."""
from contextlib import redirect_stdout
import hashlib,importlib.util,io,json
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('form_audit',ROOT/'scripts/audit_form_observability.py')
audit_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit_module)


class AuditTests(unittest.TestCase):
    def test_any_non_TRAIN_role_rejected_before_opening_arrays(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'index.json').write_text(json.dumps(dict(recordings=[dict(partition='validation',feature_path='must_not_open.npy')])))
            with patch.object(audit_module,'ROOT',root),patch.object(audit_module.np,'load',side_effect=AssertionError('Opened array')):
                with self.assertRaisesRegex(ValueError,'TRAIN'):audit_module.audit('index.json')

    def test_unique_recording_samples_not_repetition_labels_or_accuracy(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'docs').mkdir();(root/'configs').mkdir()
            (root/'configs/exercises.json').write_bytes((ROOT/'configs/exercises.json').read_bytes())
            records=[]
            for i in range(1,14):
                x=np.zeros((2,314),np.float32);x[:,132:165]=1;x[:,313]=1
                if i==3:x[:,132+16]=0
                p=root/f'{i}.npy';np.save(p,x)
                records.append(dict(partition='train',source_domain='current_rgb_full_world',source_id='synthetic_fixture',
                    exercise_id=f'E{i:02d}',feature_path=p.name,frames=2,feature_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            (root/'index.json').write_text(json.dumps(dict(recordings=records)))
            with patch.object(audit_module,'ROOT',root),redirect_stdout(io.StringIO()):audit_module.audit('index.json')
            result=json.loads((root/'results/form_feedback/observability.json').read_text())
            self.assertEqual(result['feature_frames'],26);self.assertEqual(result['recordings'],13)
            rows={r['exercise_id']:r for r in result['rows'] if r['source_id']=='all_sources'}
            self.assertEqual(rows['E03']['world_chain_fraction'],0)
            self.assertEqual(rows['E01']['world_chain_fraction'],1)
            self.assertFalse(result['runtime_activation_allowed'] or result['model_fit_performed'] or result['test_arrays_opened'])
