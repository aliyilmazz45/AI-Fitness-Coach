"""Source role and delivery boundaries, without activating research models live."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import hashlib,json,sys,tempfile,unittest
from unittest.mock import patch,MagicMock
from types import SimpleNamespace
import subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from PySide6.QtWidgets import QApplication
from ai_fitness_coach.inference.source_video import resolve_record,format_source_result
from ai_fitness_coach.capture.source_analysis import SourceAnalysisWorker
from ai_fitness_coach.ui.window import CoachWindow


def result():
    return dict(schema='source_video_result_v1',live_prediction=False,counter_updated=False,
        reference_units=3,unit_kinds=['repetition_core_view'],exercise_histogram={'E10':3},
        form_status='conditional_manual_source_unit',form_histogram={'correct':1,'incorrect':1,'unknown':1})


class SourceContractTests(unittest.TestCase):
    def test_closed_test_and_unregistered_paths_rejected_before_file_read(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);r=dict(source_path='closed.mp4',partition='test',source_domain='current_rgb_full_world')
            with patch('ai_fitness_coach.inference.source_video.sha256',side_effect=AssertionError('File opened')):
                with self.assertRaises(ValueError):resolve_record(root,dict(recordings=[r]),root/'closed.mp4')
                with self.assertRaises(ValueError):resolve_record(root,dict(recordings=[r]),root/'other.mp4')

    def test_registered_source_checksum_and_domain_are_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'source.mp4';p.write_bytes(b'synthetic file identity')
            r=dict(source_path=p.name,source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),partition='validation',source_domain='current_rgb_full_world')
            self.assertIs(resolve_record(root,dict(recordings=[r]),p),r)
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):resolve_record(root,dict(recordings=[r]),p)
            r['source_domain']='legacy_world'
            with self.assertRaises(ValueError):resolve_record(root,dict(recordings=[r]),p)

    def test_unit_names_form_condition_and_research_warning(self):
        r=result();text=format_source_result(r,{'E10':'Kol yana açma'})
        self.assertIn('koşullu tekrar içi görünüm',text);self.assertIn('ölçülmüş tekrar sayısı değildir',text)
        r['form_status']='manual_selection_required';self.assertNotIn('uygun 1',format_source_result(r,{}))
        r['live_prediction']=True
        with self.assertRaises(ValueError):format_source_result(r,{})


class SourceWorkerTests(unittest.TestCase):
    def test_existing_python_argument_list_and_result_delivery(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'configs').mkdir();(root/'configs/source_video.json').write_text('{"timeout_s":10}')
            def launch(command,**kw):
                self.assertIn('--exercise',command);self.assertEqual(command[1:3],['-X','utf8'])
                output=Path(command[command.index('--output')+1]);output.parent.mkdir(parents=True)
                output.write_text(json.dumps(result()));return SimpleNamespace(communicate=lambda **kw:('',''),returncode=0,poll=lambda:0)
            job=SourceAnalysisWorker(root,'fixture.mp4',7,'E10');received=[];job.result_ready.connect(lambda rev,r:received.append((rev,r)))
            with patch('ai_fitness_coach.capture.source_analysis.inference_python',return_value=sys.executable),patch('ai_fitness_coach.capture.source_analysis.subprocess.Popen',side_effect=launch):job.run()
            self.assertEqual(received[0][0],7);self.assertEqual(received[0][1]['reference_units'],3)

    def test_cancellation_terminates_child_without_publishing_result(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'configs').mkdir();(root/'configs/source_video.json').write_text('{"timeout_s":10}')
            process=MagicMock();process.poll.return_value=None
            process.communicate.side_effect=[subprocess.TimeoutExpired('fixture',.15),('','')]
            job=SourceAnalysisWorker(root,'fixture.mp4',1);received=[];job.result_ready.connect(lambda *a:received.append(a))
            with patch('ai_fitness_coach.capture.source_analysis.inference_python',return_value=sys.executable),patch('ai_fitness_coach.capture.source_analysis.subprocess.Popen',return_value=process),patch.object(job,'isInterruptionRequested',side_effect=[False,False,True]):job.run()
            process.terminate.assert_called_once();self.assertEqual(received,[])


class RetiredSourceDisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def test_existing_video_does_not_launch_retired_form_analysis(self):
        w=CoachWindow(ROOT,ROOT/'models/not_loaded.task')
        try:
            with patch('ai_fitness_coach.ui.window.CaptureWorker') as worker:
                w.start('existing_validation_video.mp4')
                worker.return_value.start.assert_called_once()
                self.assertEqual(w.source_jobs,set())
                self.assertFalse(hasattr(w,'start_source_analysis'))
                self.assertTrue(w.source_result_status.isHidden())
        finally:w.worker=None;w.close()
