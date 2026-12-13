"""Worker-owned exercise recognition and repetition counting (D82)."""
from dataclasses import dataclass
import json
from pathlib import Path
from ai_fitness_coach.analysis.preparation import PreparationFlow
from ai_fitness_coach.analysis.count_only import RepCoach, AutomaticCounter, load_settings
from ai_fitness_coach.analysis.live_recognition import WindowRecognizer


@dataclass(frozen=True)
class AnalysisSnapshot:
    revision: int
    mode: int
    exercise_id: str
    preparation: object
    counter: dict | None
    posture: dict | None
    notice: str
    form: dict | None = None  # Historical serialization compatibility; always None.


class AnalysisSession:
    def __init__(self, root, *, registry=None, posture_classifier=None, pose_model_path=None, form_provider=None):
        self.root = Path(root)
        catalog = json.loads((self.root/'configs/exercises.json').read_text(encoding='utf-8'))
        self.profiles = {p['id']:p for p in catalog['exercises']}
        self.runtime = json.loads((self.root/'configs/runtime.json').read_text(encoding='utf-8'))
        self.counter_settings = load_settings(root)
        self.mode = self.revision = self.exercise_id = self.last = None
        self.preparation = self.coach = self.automatic = self.posture = None
        self.counter = None
        self.counting_armed = False
        self.posture_classifier = posture_classifier
        self.pose_model_path = pose_model_path
        self.recognition_model = WindowRecognizer(self.root/'models/live_recognition_d79/model.json')

    def configure(self, mode, exercise_id, revision):
        if mode not in {0,1,2} or exercise_id not in self.profiles:
            raise ValueError('Invalid analysis context')
        if (mode,exercise_id,revision) == (self.mode,self.exercise_id,self.revision):
            return
        self.mode,self.exercise_id,self.revision = mode,exercise_id,revision
        self.preparation = self.coach = self.automatic = self.posture = self.last = None
        self.counting_armed = False
        if mode == 0:
            self.preparation = PreparationFlow(self.profiles[exercise_id],self.runtime['ready_stability_s'],self.runtime['countdown_s'])
            self.coach = RepCoach(exercise_id,self.counter_settings)
        elif mode == 1:
            self.automatic = AutomaticCounter(self.recognition_model,self.counter_settings)
        else:
            # Historical posture callers remain readable; not exposed in the D82 UI.
            from ai_fitness_coach.analysis.posture import PostureMonitor,load_posture_classifier
            p=json.loads((self.root/'configs/posture.json').read_text(encoding='utf-8'))
            classifier=self.posture_classifier or load_posture_classifier(self.root,self.pose_model_path)
            self.posture=PostureMonitor(classifier,stable_s=p['stable_s_candidate'],ema_tau_s=p['ema_tau_s_candidate'],
                max_gap_s=p['max_gap_s_candidate'],alert_after_s=p['alert_after_s_candidate'],cooldown_s=p['cooldown_s_candidate'])

    def update(self,image,world,now_s,image_size,*,world_valid=False,measurement_allowed=True):
        prep=counter=posture=None
        if now_s is None:
            if self.preparation:self.preparation.reset()
            if self.coach:self.coach.interrupt()
            if self.automatic:self.automatic.interrupt()
            notice='Kaynak zamani guvenilir degil; sayim duraklatildi.'
        elif self.mode == 0:
            prep=self.preparation.update(image if measurement_allowed else None,now_s,world_valid=world_valid and measurement_allowed)
            if prep.measurement_allowed and measurement_allowed:self.counting_armed=True
            if (self.counting_armed and measurement_allowed and world is not None and
                    prep.reason not in {'no_person','frame_gap','position_jump'}):
                self.coach.update(world,now_s)
            else:self.coach.interrupt()
            counter=self.coach.summary()
            notice='Tam cevrim sayimi aktif.' if self.counting_armed else 'Kadraj hazirligi ve geri sayim bekleniyor.'
        elif self.mode == 1:
            counter=self.automatic.update(world,now_s,measurement_allowed)
            state=counter['recognition'];eid=state.get('exercise_id') or state.get('candidate')
            name=self.profiles[eid]['turkish_name'] if eid in self.profiles else ''
            if state['label']=='recognized':notice=f"Algilanan: {name} | Sayim aktif"
            elif state['label']=='stabilizing':notice=f"Hareket taniniyor: {name} | Kararlilik bekleniyor"
            elif state['label']=='rest':notice='Dinlenme | Yeni hareket bekleniyor'
            else:notice='Hareket algilaniyor | Kisi ve gerekli eklemler gorunur olmali'
            if state['label'] in {'unknown','rest'} and counter.get('exercise_id'):
                notice='Tanima kisa sure belirsiz | Son hareketin sayaci takip ediliyor'
        else:
            posture=self.posture.update(image,now_s,image_size,paused=not measurement_allowed)
            notice='Arsiv oturma modu; aktif proje kapsaminda degil.'
        self.last=AnalysisSnapshot(self.revision,self.mode,self.exercise_id,prep,counter,posture,notice)
        return self.last

    def finish(self):
        if self.last is None:return None
        prep=self.last.preparation
        if self.preparation and self.preparation.last_time is not None:
            prep=self.preparation.update(None,self.preparation.last_time,world_valid=False)
        counter=self.last.counter
        if self.coach:
            self.coach.interrupt();counter=self.coach.summary()
        if self.automatic:
            self.automatic.interrupt();counter=self.automatic.summary()
        posture=self.last.posture
        if self.posture:
            self.posture.state='paused';self.posture.bad_since=None;posture=self.posture.snapshot()
        self.last=AnalysisSnapshot(self.revision,self.mode,self.exercise_id,prep,counter,posture,self.last.notice)
        return self.last
