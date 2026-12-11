"""Cancelable source inference in the existing Torch Python, away from Qt UI."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
from uuid import uuid4
from PySide6.QtCore import QThread,Signal


def inference_python(root):
    override=os.environ.get('FITNESS_TRAINING_PYTHON')
    pointer=Path(root)/'results/current13_pipeline/latest.json'
    prior=json.loads(pointer.read_text(encoding='utf-8')).get('training_python') if pointer.exists() else None
    candidate=override or prior or shutil.which('python')
    if not candidate or not Path(candidate).is_file():
        raise RuntimeError('Model Python ortamı bulunamadı; FITNESS_TRAINING_PYTHON yolunu kontrol et.')
    return str(candidate)


class SourceAnalysisWorker(QThread):
    result_ready=Signal(int,object)
    problem=Signal(int,str)

    def __init__(self,root,video,revision,exercise_id=None,parent=None):
        super().__init__(parent);self.root=Path(root);self.video=Path(video)
        self.revision=revision;self.exercise_id=exercise_id

    def run(self):
        process=None
        try:
            config=json.loads((self.root/'configs/source_video.json').read_text(encoding='utf-8'))
            output=self.root/'results/source_video'/('gui_'+uuid4().hex+'.json')
            command=[inference_python(self.root),'-X','utf8',str(self.root/'scripts/analyze_source_video.py'),
                     '--video',str(self.video.resolve()),'--output',str(output)]
            if self.exercise_id is not None:command+=['--exercise',self.exercise_id]
            if self.isInterruptionRequested():return
            process=subprocess.Popen(command,cwd=self.root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                text=True,encoding='utf-8',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            started=time.monotonic()
            while True:
                if self.isInterruptionRequested():return
                if time.monotonic()-started>config['timeout_s']:raise TimeoutError('Kaynak video model analizi süre sınırını aştı.')
                try:stdout,stderr=process.communicate(timeout=.15);break
                except subprocess.TimeoutExpired:pass
            if process.returncode:raise RuntimeError((stderr or stdout or 'Model analizi başarısız.').strip()[-2500:])
            if self.isInterruptionRequested():return
            result=json.loads(output.read_text(encoding='utf-8'));result['result_path']=str(output)
            self.result_ready.emit(self.revision,result)
        except Exception as exc:
            if not self.isInterruptionRequested():self.problem.emit(self.revision,str(exc))
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:process.communicate(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.communicate()
