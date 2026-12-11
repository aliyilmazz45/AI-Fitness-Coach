"""Per-source analysis owned by the capture worker, independent of UI refresh."""
from dataclasses import dataclass
import json
from pathlib import Path

from ai_fitness_coach.analysis.preparation import PreparationFlow
from ai_fitness_coach.analysis.counter_profiles import load_counter_profiles,build_counter_session
from ai_fitness_coach.analysis.motion_signals import MotionSignalExtractor,ComponentRange,project_bilateral_phase
from ai_fitness_coach.analysis.posture import PostureMonitor,load_posture_classifier
from ai_fitness_coach.analysis.form_feedback import FormFeedbackMonitor,unknown_feedback
from ai_fitness_coach.analysis.live_coach import LiveRepCoach,load_counter_settings,load_form_bank,load_sequence_model,load_view_requirements
from ai_fitness_coach.analysis.live_recognition import LiveRecognizer,WindowRecognizer

# D79 offline validation status shown to the user (results/rep_counter_d79, results/rep_form_d79).
COUNT_GT_EXERCISES={'E01','E08','E09','E10','E11','E12','E13'}


@dataclass(frozen=True)
class AnalysisSnapshot:
    revision: int
    mode: int
    exercise_id: str
    preparation: object
    counter: dict | None
    posture: dict | None
    notice: str
    form: dict | None = None


class AnalysisSession:
    def __init__(self,root,*,registry=None,posture_classifier=None,pose_model_path=None,form_provider=None):
        self.root=Path(root)
        catalog=json.loads((self.root/'configs/exercises.json').read_text(encoding='utf-8'))
        self.profiles={p['id']:p for p in catalog['exercises']}
        self.runtime=json.loads((self.root/'configs/runtime.json').read_text(encoding='utf-8'))
        self.posture_settings=json.loads((self.root/'configs/posture.json').read_text(encoding='utf-8'))
        self.registry=registry if registry is not None else load_counter_profiles(root)
        self.form_monitor=FormFeedbackMonitor(form_provider,**{k:v for k,v in self.runtime['form_feedback'].items() if k!='status'})
        self.extractor=MotionSignalExtractor(catalog['exercises'])
        self.posture_classifier=posture_classifier if posture_classifier is not None else load_posture_classifier(root,pose_model_path)
        self.mode=None;self.revision=None;self.exercise_id=None;self.last=None
        self.preparation=None;self.counter=None;self.posture=None;self.coach=None
        self.counter_settings,_=load_counter_settings(self.root)
        self.form_bank=load_form_bank(self.root)
        self.sequence_model=load_sequence_model(self.root)
        self.view_requirements=load_view_requirements(self.root)
        self.recognizer=None;self.auto_coaches={};self.auto_exercise=None
        try:
            self.recognition_model=WindowRecognizer(self.root/'models/live_recognition_d79/model.json')
        except Exception:
            self.recognition_model=None

    def configure(self,mode,exercise_id,revision):
        if mode not in {0,1,2} or exercise_id not in self.profiles:raise ValueError('Invalid analysis context')
        if (mode,exercise_id,revision)==(self.mode,self.exercise_id,self.revision):return
        self.mode,self.exercise_id,self.revision=mode,exercise_id,revision
        self.preparation=None;self.counter=None;self.posture=None;self.last=None;self.coach=None
        self.counting_armed=False
        self.form_monitor.reset()
        if mode==0:
            self.preparation=PreparationFlow(self.profiles[exercise_id],self.runtime['ready_stability_s'],self.runtime['countdown_s'])
            if self.registry['profiles'][exercise_id]['enabled']:
                self.counter=build_counter_session(self.registry,exercise_id)
            # D79: self-calibrating counter + per-repetition form replaces the closed D78 profiles.
            self.coach=LiveRepCoach(exercise_id,settings=self.counter_settings,form_bank=self.form_bank,root=self.root,sequence_model=self.sequence_model,view_requirements=self.view_requirements)
        elif mode==1:
            self.recognizer=LiveRecognizer(self.recognition_model) if self.recognition_model is not None else None
            self.auto_coaches={};self.auto_exercise=None
        elif mode==2:
            p=self.posture_settings
            self.posture=PostureMonitor(self.posture_classifier,stable_s=p['stable_s_candidate'],
                ema_tau_s=p['ema_tau_s_candidate'],max_gap_s=p['max_gap_s_candidate'],
                alert_after_s=p['alert_after_s_candidate'],cooldown_s=p['cooldown_s_candidate'])

    def _signals(self,image,world,state):
        profile=self.registry['profiles'][self.exercise_id]
        active=profile.get('validated_active_side')  # Never infer from foot depth without calibration.
        frame=self.extractor.extract(self.exercise_id,world,coordinate_space='world_xyz',image=image,
            tracking_side=state.selected_chain,active_side=active)
        key={'E01':'knee_angle_deg','E02':'elbow_angle_deg','E03':'elbow_angle_deg','E05':'elbow_angle_deg',
             'E06':'elbow_angle_deg','E07':'trunk_lateral_abs_deg','E08':'elbow_angle_deg',
             'E09':'knee_angle_deg','E10':'arm_abduction_deg','E11':'leg_abduction_deg','E13':'shoulder_extension_deg'}.get(self.exercise_id)
        if key is None:
            ranges=profile.get('component_ranges')
            if not ranges:raise ValueError('Validated bilateral component ranges are required')
            ranges={name:ComponentRange(**values) for name,values in ranges.items()}
            return {channel:project_bilateral_phase(signal,ranges,
                baseline_fraction=profile.get('baseline_fraction',.2),target_fraction=profile.get('target_fraction',.8))
                for channel,signal in frame.channels.items()}
        return {channel:signal.values.get(key) if signal.valid else None for channel,signal in frame.channels.items()}

    def update(self,image,world,now_s,image_size,*,world_valid=False,measurement_allowed=True):
        prep=None;counter=None;posture=None;form=None
        if now_s is None:
            self.form_monitor.reset()
            if self.preparation:self.preparation.reset()
            if self.counter:
                for engine in self.counter.engines.values():
                    if engine.last_time is not None:engine.interrupt(engine.last_time,'invalid_source_clock')
                    else:engine.clear_phase()
                self.counter.active_side=None
            if self.coach:self.coach.interrupt()
            if self.posture:
                self.posture.state='unmeasurable';self.posture.candidate=None;self.posture.since=None
                self.posture.bad_since=None;self.posture.filtered=None;self.posture.last_center=None
            snapshot=AnalysisSnapshot(self.revision,self.mode,self.exercise_id,None,None,None,
                                      'Kaynak zamanı güvenilir değil; süre ve sayım çalıştırılmadı.',
                                      unknown_feedback('source_clock') if self.mode==0 else None)
            self.last=snapshot;return snapshot
        if self.mode==0:
            prep=self.preparation.update(image if measurement_allowed else None,now_s,
                                         world_valid=world_valid and measurement_allowed)
            allowed=prep.measurement_allowed and measurement_allowed
            form,form_by_channel=self.form_monitor.update(self.exercise_id,image,world,now_s,
                channels=self.registry['profiles'][self.exercise_id]['channels'],measurement_allowed=allowed,
                reset_measurements=prep.reset_measurements,
                visibility=self.profiles[self.exercise_id]['visibility_threshold_candidate'])
            if self.coach is not None and self.counter is None:
                # D79: preparation (Ghost/framing/countdown) arms counting once; afterwards a
                # temporary framing pause must not drop repetitions. The counter keeps its own
                # visibility/gap checks, so missing pose still breaks the cycle (no invented reps).
                if allowed:self.counting_armed=True
                # Strict 0.7-visibility framing resets are for the Ghost gate; only a lost person,
                # a frame gap or a position jump (possible identity switch) breaks the cycle here.
                if (self.counting_armed and measurement_allowed and world is not None
                        and prep.reason not in {'no_person','frame_gap','position_jump'}):
                    self.coach.update(world,now_s)
                else:
                    self.coach.interrupt()
                counter=self.coach.summary()
                if self.coach.feedback is not None:form=self.coach.feedback
                validated=self.exercise_id in COUNT_GT_EXERCISES
                notice=('Tam çevrim sayımı aktif (kişiye uyarlanan aralık). '+
                        ('Sayaç kaynak tekrar etiketleriyle doğrulandı.' if validated else
                         'Bu hareket için kaynakta tekrar sayısı etiketi yok; sayım doğrulanmamış.')
                        if self.counting_armed else 'Kadraj ve Ghost hazırlığı aktif. Hazır olunca sayım başlar.')
                if self.coach.view_guidance:notice+=f' Form için {self.coach.view_guidance}.'
            elif self.counter is None:
                counter=dict(available=False,total=0,correct=0,incorrect=0,unknown=0,partial=0)
                notice='Kadraj ve Ghost hazırlığı aktif. Bu hareketin sayım/form doğrulaması sürüyor.'
            else:
                signals=self._signals(image,world,prep) if allowed else {}
                self.counter.update(signals,now_s,measurement_allowed=allowed,reset_measurements=prep.reset_measurements,
                                    form_by_channel=form_by_channel)
                counter=dict(available=True,**self.counter.summary())
                notice='Tam çevrim sayımı aktif. Form modeli yoksa tekrarlar belirsizdir.'
        elif self.mode==2:
            posture=self.posture.update(image,now_s,image_size,paused=not measurement_allowed)
            notice=('Oturma geometrisi deneysel; kişi bağımsız ve tıbbi doğruluk doğrulanmadı.'
                    if self.posture_classifier else 'Oturma süre takibi aktif; duruş kararı kalibrasyon doğrulamasını bekliyor.')
        elif self.mode==1 and self.recognizer is not None:
            counter,notice,form=self._auto_update(image,world,now_s,measurement_allowed)
        else:notice='Canlı otomatik tanıma doğrulanmayı bekliyor; kaynak video sonucu kayıt sonunda gösterilir.'
        snapshot=AnalysisSnapshot(self.revision,self.mode,self.exercise_id,prep,counter,posture,notice,form)
        self.last=snapshot;return snapshot

    def _auto_update(self,image,world,now_s,measurement_allowed):
        state=self.recognizer.update(world if measurement_allowed else None,now_s)
        if state['label']=='recognized':
            eid=state['exercise_id']
            if eid!=self.auto_exercise:
                if self.auto_exercise in self.auto_coaches:self.auto_coaches[self.auto_exercise].interrupt()
                self.auto_exercise=eid
                self.auto_coaches.setdefault(eid,LiveRepCoach(eid,settings=self.counter_settings,form_bank=self.form_bank,root=self.root,sequence_model=self.sequence_model,view_requirements=self.view_requirements))
        coach=self.auto_coaches.get(self.auto_exercise)
        if coach is not None:
            if measurement_allowed and world is not None and state['label'] in {'recognized','stabilizing'}:coach.update(world,now_s)
            else:coach.interrupt()
        name=lambda e:self.profiles[e].get('turkish_name') or self.profiles[e]['name']
        if state['label']=='recognized':
            notice=f"Otomatik tanıma: {name(state['exercise_id'])} (%{100*state['probability']:.0f}) • tam çevrim sayımı aktif."
        elif state['label']=='stabilizing':
            notice=f"Hareket tanınıyor: {name(state['candidate'])} (%{100*state['probability']:.0f}) • kararlılık bekleniyor."
        elif state['label']=='rest':
            notice='Dinlenme / egzersiz hareketi yok • sayım beklemede.'
        else:
            notice='Bilinmeyen hareket veya yetersiz görünürlük • sayım yapılmıyor.'
        if coach is None:
            counter=dict(available=True,total=0,correct=0,incorrect=0,unknown=0,partial=0)
        else:
            counter=dict(coach.summary(),exercise_id=self.auto_exercise)
        form=coach.feedback if coach is not None and coach.feedback is not None else None
        totals={e:c.summary()['total'] for e,c in self.auto_coaches.items() if c.summary()['total']}
        if len(totals)>1:notice+=' Önceki: '+', '.join(f"{e} {n}" for e,n in totals.items() if e!=self.auto_exercise)
        return counter,notice,form

    def finish(self):
        if self.last is None:return None
        prep=self.last.preparation;counter=self.last.counter;posture=self.last.posture
        if self.preparation and self.preparation.last_time is not None:
            prep=self.preparation.update(None,self.preparation.last_time,world_valid=False)
        if self.counter:
            for engine in self.counter.engines.values():
                if engine.last_time is not None:engine.interrupt(engine.last_time,'source_ended')
            counter=dict(available=True,**self.counter.summary())
        elif self.coach:
            self.coach.interrupt()
            counter=self.coach.summary()
        elif self.auto_coaches and self.auto_exercise in self.auto_coaches:
            counter=dict(self.auto_coaches[self.auto_exercise].summary(),exercise_id=self.auto_exercise)
        if self.posture:
            self.posture.state='paused';self.posture.bad_since=None
            posture=self.posture.snapshot()
        self.form_monitor.reset()
        self.last=AnalysisSnapshot(self.revision,self.mode,self.exercise_id,prep,counter,posture,self.last.notice,
                                  unknown_feedback('source_ended') if self.mode==0 else None)
        return self.last
