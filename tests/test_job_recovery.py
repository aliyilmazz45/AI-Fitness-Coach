"""Interrupted writers must never look like active training or lose checkpoints."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from ai_fitness_coach.analysis.job_health import inspect_job
from ai_fitness_coach.data.pose_cache import cache_lock
import resume_current13 as recovery
from report_project_status import effective_pipeline_state


class RecoveryTests(unittest.TestCase):
    def test_current_console_preparation_supersedes_abandoned_model_waiter(self):
        prior = dict(observed_status='interrupted_no_writer', writer_active=False, report=dict(stage='wait_for_TRAIN_RGB'))
        owner = dict(observed_status='running', writer_active=True, report=dict(stage='TRAIN_RGB'))
        observed = effective_pipeline_state(prior, owner)
        self.assertEqual(observed['status'], 'running_upstream_preparation')
        self.assertEqual(observed['stage'], 'TRAIN_RGB')
        owner['report']['stage'] = 'automatic_model_pipeline'
        self.assertEqual(effective_pipeline_state(prior, owner)['status'], 'starting_model_pipeline')
        owner['observed_status'] = 'interrupted_no_writer'
        self.assertEqual(effective_pipeline_state(prior, owner)['status'], 'interrupted_no_writer')

    def test_free_writer_lock_invalidates_running_metadata_even_when_fresh(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'latest.json').write_text(json.dumps(dict(status='running')))
            self.assertEqual(inspect_job(path)['observed_status'], 'interrupted_no_writer')
            with cache_lock(path):
                self.assertEqual(inspect_job(path)['observed_status'], 'running')
                self.assertEqual(inspect_job(path, now=9e9)['observed_status'], 'running_heartbeat_stale')
            self.assertEqual(inspect_job(path)['observed_status'], 'interrupted_no_writer')

    def test_completed_jobs_and_absent_jobs_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertEqual(inspect_job(path)['observed_status'], 'not_started')
            (path / 'latest.json').write_text(json.dumps(dict(status='complete')))
            self.assertEqual(inspect_job(path)['observed_status'], 'complete')

    def test_active_writer_prevents_duplicate_and_complete_TRAIN_skips_extraction(self):
        raw = dict(writer_active=True, report=dict(status='running', completed_videos=3))
        idle = dict(writer_active=False, report=None)
        with patch.object(recovery, 'inspect_job', side_effect=[raw, idle, idle]):
            self.assertEqual(recovery.recovery_plan()['action'], 'wait_for_existing_TRAIN')
        with patch.object(recovery, 'inspect_job', side_effect=[idle, idle, raw]):
            self.assertEqual(recovery.recovery_plan()['action'], 'keep_existing_writer')
        raw = dict(writer_active=False, report=dict(status='complete_TRAIN_preprocessing_not_training_approval', completed_videos=27))
        with patch.object(recovery, 'inspect_job', side_effect=[raw, idle, idle]):
            self.assertEqual(recovery.recovery_plan()['action'], 'continue_pipeline')

    def test_recovery_orders_stages_and_changes_only_upstream_run_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_dir = root / 'results/rehab26_current_rgb'; raw_dir.mkdir(parents=True)
            (raw_dir / 'latest.json').write_text(json.dumps(dict(run_id='old', status='running', completed_videos=3)))
            config_path = root / 'configs/current13_pipeline.json'; config_path.parent.mkdir()
            config_path.write_text(json.dumps(dict(train_rgb_run='old', seed=42, final_test_evaluation_allowed=False)))
            commands = []

            class Child:
                pid = 123
                returncode = 0
                def __init__(self, args, **kwargs):
                    commands.append(args[4])
                    kwargs['stdout'].write(b'contract fixture only')
                    if args[4] == 'scripts/prepare_rehab26_rgb.py':
                        (raw_dir / 'latest.json').write_text(json.dumps(dict(run_id='resumed', status='complete_TRAIN_preprocessing_not_training_approval', completed_videos=27)))
                    if args[4] == 'scripts/run_current13_pipeline.py':
                        self_test = json.loads(config_path.read_text())
                        if self_test['train_rgb_run'] != 'resumed': raise AssertionError('Stale upstream identity')
                def poll(self): return self.returncode

            with patch.object(recovery, 'ROOT', root), patch.object(recovery, 'OUT', root / 'results/current13_lifecycle'), patch.object(recovery, 'environment_preflight', return_value=dict(training_python=sys.executable)), patch.object(recovery.subprocess, 'Popen', Child), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(recovery.run(), 0)
            self.assertEqual(commands, ['scripts/prepare_rehab26_rgb.py', 'scripts/prepare_rehab26_validation_rgb.py',
                                        'scripts/resolve_rehab26_alignment.py', 'scripts/run_current13_pipeline.py'])
            self.assertEqual(json.loads(config_path.read_text()), dict(train_rgb_run='resumed', seed=42, final_test_evaluation_allowed=False))
            state = json.loads((root / 'results/current13_lifecycle/latest.json').read_text())
            self.assertEqual(state['status'], 'complete')
            self.assertEqual(len(state['completed_stages']), 4)

    def test_already_completed_package_does_not_spawn_or_probe_interpreters(self):
        with patch.object(recovery, 'recovery_plan', return_value=dict(action='already_complete')), \
             patch.object(recovery, 'environment_preflight') as environment, \
             patch.object(recovery.subprocess, 'Popen') as spawn, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(recovery.run(), 0)
            environment.assert_not_called()
            spawn.assert_not_called()

    def test_completed_proof_requires_unchanged_model_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model.pt'; model.write_bytes(b'proof fixture only')
            summary_path = root / 'summary.json'
            summary = dict(architectures={'gru': dict(checkpoint='model.pt', checkpoint_sha256=recovery.sha256(model))},
                           selected_architecture='gru', selected_checkpoint='model.pt',
                           runtime_activation_allowed=False, final_test_evaluated=False)
            summary_path.write_text(json.dumps(summary))
            (root / 'verification.json').write_text(json.dumps(dict(passed=True, scaler_TRAIN_refit_reproduced=True, summary_sha256=recovery.sha256(summary_path))))
            guard = root / 'guard.txt'; guard.write_text('unchanged')
            pipeline = dict(status='complete_conditional_current13_package_not_live_acceptance', model_summary_path='summary.json',
                            model_summary_sha256=recovery.sha256(summary_path), frozen_provenance_sha256={'guard.txt': recovery.sha256(guard)})
            with patch.object(recovery, 'ROOT', root):
                self.assertEqual(recovery.completed_artifacts(pipeline), dict(verified=True, reports_ready=False))
                model.write_bytes(b'changed')
                self.assertFalse(recovery.completed_artifacts(pipeline)['verified'])

    def test_missing_dependencies_fail_before_hours_of_data_processing(self):
        with patch.object(recovery, 'training_python', return_value=Path(sys.executable)), \
             patch.object(recovery.subprocess, 'run', return_value=SimpleNamespace(returncode=1, stdout='', stderr='dependency missing')):
            with self.assertRaisesRegex(RuntimeError, 'dependencies unavailable'):
                recovery.environment_preflight()

    def test_same_upstream_run_keeps_protocol_bytes_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'results/rehab26_current_rgb'; raw.mkdir(parents=True)
            (raw / 'latest.json').write_text(json.dumps(dict(run_id='same', status='complete_TRAIN_preprocessing_not_training_approval', completed_videos=27)))
            config = root / 'configs/current13_pipeline.json'; config.parent.mkdir()
            original = json.dumps(dict(train_rgb_run='same', seed=42), indent=4) + '\n'
            config.write_text(original)
            calls = []

            class Child:
                pid = 123
                returncode = 0
                def __init__(self, args, **kwargs):
                    calls.append(args[4]); kwargs['stdout'].write(b'contract fixture')
                def poll(self): return 0

            with patch.object(recovery, 'ROOT', root), patch.object(recovery, 'OUT', root / 'results/current13_lifecycle'), patch.object(recovery, 'environment_preflight', return_value=dict(training_python=sys.executable)), patch.object(recovery.subprocess, 'Popen', Child), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(recovery.run(), 0)
            self.assertEqual(config.read_text(), original)
            self.assertNotIn('scripts/prepare_rehab26_rgb.py', calls)

    def test_adopted_writer_can_complete_without_second_extractor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'configs/current13_pipeline.json'; config.parent.mkdir()
            config.write_text(json.dumps(dict(train_rgb_run='same', seed=42)))
            complete = dict(writer_active=False, report=dict(run_id='same', status='complete_TRAIN_preprocessing_not_training_approval', completed_videos=27))
            plan = dict(action='wait_for_existing_TRAIN', raw=complete, pipeline=dict(report=None))
            calls = []

            class Child:
                pid = 123
                returncode = 0
                def __init__(self, args, **kwargs):
                    calls.append(args[4]); kwargs['stdout'].write(b'contract fixture')
                def poll(self): return 0

            with patch.object(recovery, 'ROOT', root), patch.object(recovery, 'OUT', root / 'results/current13_lifecycle'), patch.object(recovery, 'recovery_plan', return_value=plan), patch.object(recovery, 'inspect_job', return_value=complete), patch.object(recovery, 'environment_preflight', return_value=dict(training_python=sys.executable)), patch.object(recovery.subprocess, 'Popen', Child), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(recovery.run(), 0)
            self.assertEqual(calls, ['scripts/prepare_rehab26_validation_rgb.py', 'scripts/resolve_rehab26_alignment.py', 'scripts/run_current13_pipeline.py'])


if __name__ == '__main__': unittest.main()
