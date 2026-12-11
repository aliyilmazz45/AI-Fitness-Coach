"""Per-source analysis owned by the capture worker, independent of UI refresh."""
from dataclasses import dataclass
import json
from pathlib import Path

from ai_fitness_coach.analysis.preparation import PreparationFlow
from ai_fitness_coach.analysis.counter_profiles import load_counter_profiles,build_counter_session
from ai_fitness_coach.analysis.motion_signals import MotionSignalExtractor,ComponentRange,project_bilateral_phase
from ai_fitness_coach.analysis.posture import PostureMonitor,load_posture_classifier
from ai_fitness_coach.analysis.form_feedback import FormFeedbackMonitor,unknown_feedback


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
        self.preparation=None;self.counter=None;self.posture=None

    def configure(self,mode,exercise_id,revision):
        if mode not in {0,1,2} or exercise_id not in self.profiles:raise ValueError('Invalid analysis context')
        if (mode,exercise_id,revision)==(self.mode,self.exercise_id,self.revision):return
        self.mode,self.exercise_id,self.revision=mode,exercise_id,revision
        self.preparation=None;self.counter=None;self.posture=None;self.last=None
        self.form_monitor.reset()
        if mode==0:
            self.preparation=PreparationFlow(self.profiles[exercise_id],self.runtime['ready_stability_s'],self.runtime['countdown_s'])
            if self.registry['profiles'][exercise_id]['enabled']:
                self.counter=build_counter_session(self.registry,exercise_id)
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
            if self.counter is None:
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
        else:notice='Canlı otomatik tanıma doğrulanmayı bekliyor; kaynak video sonucu kayıt sonunda gösterilir.'
        snapshot=AnalysisSnapshot(self.revision,self.mode,self.exercise_id,prep,counter,posture,notice,form)
        self.last=snapshot;return snapshot

    def finish(self):
        if self.last is None:return None
        prep=self.last.preparation;counter=self.last.counter;posture=self.last.posture
        if self.preparation and self.preparation.last_time is not None:
            prep=self.preparation.update(None,self.preparation.last_time,world_valid=False)
        if self.counter:
            for engine in self.counter.engines.values():
                if engine.last_time is not None:engine.interrupt(engine.last_time,'source_ended')
            counter=dict(available=True,**self.counter.summary())
        if self.posture:
            self.posture.state='paused';self.posture.bad_since=None
            posture=self.posture.snapshot()
        self.form_monitor.reset()
        self.last=AnalysisSnapshot(self.revision,self.mode,self.exercise_id,prep,counter,posture,self.last.notice,
                                  unknown_feedback('source_ended') if self.mode==0 else None)
        return self.last
