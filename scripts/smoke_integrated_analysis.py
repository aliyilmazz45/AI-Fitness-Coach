"""Real video lifecycle plus clearly simulated timing of real source still poses."""
import json,os,sys
from datetime import datetime,timezone
import uuid
from pathlib import Path
from time import monotonic,perf_counter,sleep

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication
from ai_fitness_coach.ui.window import CoachWindow
from ai_fitness_coach.capture.worker import FramePacket
from ai_fitness_coach.analysis.session import AnalysisSession
from ai_fitness_coach.analysis.posture import load_posture_classifier,PostureGeometry


def pump(app,predicate,timeout=15):
    end=monotonic()+timeout
    while not predicate() and monotonic()<end:app.processEvents();sleep(.005)
    if not predicate():raise RuntimeError('UI smoke timeout')


class StillWorker:
    source='existing_source_still_replay'
    packet=None
    def take_latest(self):
        p=self.packet;self.packet=None;return p


def run():
    app=QApplication.instance() or QApplication([])
    window=CoachWindow(ROOT,ROOT/'models/pose_landmarker_full.task');window.show()
    video=next((ROOT/'data/raw/seven/extracted').rglob('*squat_good*.mp4'))
    try:
        window.start(str(video));pump(app,lambda:window.pose_frames>=50)
        window.stop();pump(app,lambda:window.worker is None)
        manual=window.smoke_report()
        if manual['errors'] or manual['worker_processed_frames']<50 or manual['last_counter']['available']:
            raise AssertionError('Real video integration failure or accidental unvalidated counter activation')
        window.mode.setCurrentIndex(2)
        classifier=load_posture_classifier(ROOT)
        if classifier is None:raise ValueError('Posture calibration is unavailable')
        source_report=json.loads((ROOT/'results/posture_geometry/latest.json').read_text())
        # These are illustrative TRAIN examples selected for correct source-label
        # predictions, not independent accuracy or video ground-truth evidence.
        examples=[]
        for label in ['suitable','forward_lean','backward_lean']:
            chosen=next(r for r in source_report['records'] if r['partition']=='train' and r['label']==label
                        and r['geometry']['valid'] and classifier.predict(PostureGeometry(**r['geometry']))[0]==label)
            image=cv2.imread(str(ROOT/chosen['source_path']))
            # Locate the pose cache via source SHA and the recorded extractor spec.
            import hashlib
            key=hashlib.sha256(json.dumps(dict(source_sha256=chosen['sha256'],**source_report['artifact']['pose_spec']),sort_keys=True).encode()).hexdigest()
            with np.load(ROOT/'data/interim/posture_pose_cache'/(key+'.npz'),allow_pickle=False) as data:points=data['points'].copy()
            examples.append((label,chosen['source_path'],image,points))
        session=AnalysisSession(ROOT);session.configure(2,'E01',1)
        stub=StillWorker();window.worker=stub;window.analysis_revision=1
        window.status.setText('Veri seti örnekleri • Simüle zamanla arayüz kontrolü')
        snapshots=[];frame_id=0
        for label,path,bgr,points in examples:
            for i in range(120):
                snapshot=session.update(points,None,frame_id/30,(bgr.shape[1],bgr.shape[0]))
                stub.packet=FramePacket(frame_id,bgr,points,None,0,0,perf_counter(),source_timestamp_s=frame_id/30,analysis=snapshot)
                window.refresh();app.processEvents();frame_id+=1
            snapshots.append(dict(source_label=label,displayed_state=snapshot.posture['state'],source_path=path,
                                  durations=snapshot.posture['durations']))
            window.grab().save(str(ROOT/'results'/f'posture_{label}_preview.png'))
        for i in range(30):
            snapshot=session.update(None,None,frame_id/30,(640,480));frame_id+=1
        final=session.finish();window.show_analysis(final,finished=True)
        window.last_session_summary=final;window.worker=None
        if any(s['source_label']!=s['displayed_state'] for s in snapshots):raise AssertionError('Still demo state did not stabilize')
        durations=final.posture['durations']
        if not all(durations[k]>0 for k in ['suitable','unsuitable','unmeasurable']):raise AssertionError('Posture duration bucket is missing')
        if abs(sum(durations.values())-(frame_id-1)/30)>1e-8:raise AssertionError('Duration conservation failure')
        report=dict(manual_real_video=manual,posture_still_replay=dict(clock='simulated_30Hz',frames=frame_id,
                    selected_train_examples=snapshots,final=final.posture,gui_text=window.analysis_status.text()),
                    real_camera_test_performed=False,new_training_capture=False,
                    limitations=['Still poses repeated at simulated timestamps validate wiring/timing, not natural-video posture accuracy',
                                 'Selected correct train examples are illustrative, not holdout evidence'])
        data=json.dumps(report,indent=2)
        runs=ROOT/'results/integrated_analysis/runs';runs.mkdir(parents=True,exist_ok=True)
        run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
        with (runs/(run_id+'.json')).open('x',encoding='utf-8') as stream:stream.write(data)
        (ROOT/'results/integrated_analysis_smoke.json').write_text(data,encoding='utf-8')
        print(json.dumps(dict(real_video_frames=manual['worker_processed_frames'],posture_durations=durations,
                              posture_states=[s['displayed_state'] for s in snapshots],errors=manual['errors'])),flush=True)
    finally:
        if isinstance(window.worker,StillWorker):window.worker=None
        window.close();pump(app,lambda:window.worker is None)


if __name__=='__main__':run()
