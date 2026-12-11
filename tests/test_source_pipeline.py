"""Orchestration safety: STOP/absent raw writer cannot start training/extraction."""
import contextlib,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import finish_seven_training as pipeline


class SourcePipelineTests(unittest.TestCase):
    def execute(self,root,*,ready=False,stop=False):
        metadata=root/'results/g6_group_review/source_local_proposals.csv';metadata.parent.mkdir(parents=True)
        metadata.write_text('source_id,local_path,proposed_partition\nseven,training.mp4,train\nseven,closed.mp4,test\n')
        python=root/'training-python.exe';python.touch();cache=root/'cache';cache.mkdir()
        if ready:(cache/'key.npz').touch()
        if stop:
            marker=root/'results/g6_pose_extraction/STOP';marker.parent.mkdir(parents=True);marker.touch()
        calls=[]
        def child(command,**kwargs):calls.append(command);return SimpleNamespace(returncode=0)
        with patch.object(pipeline,'ROOT',root),patch.object(pipeline,'CACHE',cache),\
             patch.object(pipeline,'candidate_queue',return_value=[dict(local_path='training.mp4',sha256='digest')]),\
             patch.object(pipeline,'extractor_spec',return_value={}),patch.object(pipeline,'cache_key',return_value='key'),\
             patch.object(pipeline,'cache_lock',side_effect=lambda p:contextlib.nullcontext()),\
             patch.object(pipeline.subprocess,'run',side_effect=child),\
             patch.object(sys,'argv',['finish_seven_training','--training-python',str(python),'--max-wait-s','1','--poll-s','1']):
            pipeline.run()
        return calls

    def test_explicit_stop_preserves_completed_work_and_starts_no_child(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaisesRegex(RuntimeError,'STOP'):self.execute(root,stop=True)
            self.assertTrue((root/'results/g6_pose_extraction/STOP').exists())
            self.assertFalse((root/'results/seven_pipeline/train.log').exists())

    def test_missing_writer_does_not_launch_a_replacement(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaisesRegex(RuntimeError,'Raw writer stopped'):self.execute(root)
            self.assertFalse((root/'results/seven_pipeline/train.log').exists())

    def test_ready_inputs_chain_training_verification_without_raw_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);calls=self.execute(root,ready=True)
            self.assertEqual(len(calls),7)
            self.assertTrue(any('scripts/train_temporal_bags.py' in c for c in calls))
            self.assertTrue(any('scripts/verify_temporal_bags.py' in c for c in calls))
            self.assertTrue(any('scripts/analyze_source_errors.py' in c for c in calls))
            self.assertFalse(any('scripts/extract_pose_cache.py' in c for c in calls))
            status=json.loads((root/'results/seven_pipeline/status.json').read_text())
            self.assertFalse(status['runtime_activation_allowed']);self.assertFalse(status['final_test_evaluated'])
