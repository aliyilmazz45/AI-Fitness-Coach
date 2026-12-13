"""Regression for Windows sharing violations that previously stopped the chain."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))


class TrainingStatusIOTests(unittest.TestCase):
    def test_existing_status_remains_writable_when_windows_denies_replace(self):
        for module_name,function_name in [('resume_recognition_counter','write'),('train_recognition_counter','atomic_json')]:
            module=importlib.import_module(module_name)
            with self.subTest(module=module_name),tempfile.TemporaryDirectory() as d:
                path=Path(d)/'status.json';path.write_text('{"status":"old"}')
                with patch.object(Path,'replace',side_effect=PermissionError('Windows sharing violation')),patch.object(module.time,'sleep'):
                    getattr(module,function_name)(path,{'status':'running','epoch':10})
                self.assertEqual(json.loads(path.read_text()),{'status':'running','epoch':10})
