"""G2 prototype: real pose output, without fabricated exercise predictions."""
import json
import logging
import os
from collections import deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QFontDatabase, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ai_fitness_coach.capture.worker import CaptureWorker
from ai_fitness_coach.ui.skeleton import visible_landmarks, draw_skeleton
from ai_fitness_coach.analysis.preparation import PreparationFlow
from ai_fitness_coach.ui.ghost import load_ghost, draw_ghost
from ai_fitness_coach.analysis.job_health import background_status

# Simple pose-only display; no additional face/hand models or quality controls.


class CoachWindow(QMainWindow):
    def __init__(self, root: Path, model_path: Path):
        super().__init__()
        # Windows offscreen testing does not discover system fonts automatically.
        if not QFontDatabase.families():
            font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoeui.ttf"
            if font_path.is_file():
                QFontDatabase.addApplicationFont(str(font_path))
        self.setFont(QFont("Segoe UI", 10))
        self.root, self.model_path = root, model_path
        self.worker = None
        self.source_jobs = set()
        self.source_revision = 0
        self.source_playback_complete = False
        self.pending_source_result = None
        self.last_source_result = None
        self.stopping = False
        self.closing = False
        self.displayed_frames = 0
        self.pose_frames = 0
        self.heartbeat = 0
        self.inference_times = deque(maxlen=300)
        self.errors = []
        self.first_display = None
        self.last_display = None
        self.session_displayed = 0
        self.setWindowTitle("AI Fitness Coach - Otomatik Egzersiz Sayaci")
        self.resize(1120, 790)
        container = QWidget()
        self.setCentralWidget(container)
        layout = QVBoxLayout(container)
        title = QLabel("AI FITNESS COACH")
        title.setStyleSheet("font-size:26px; font-weight:700; color:#6ee7b7")
        layout.addWidget(title)
        layout.addWidget(QLabel("13 hareket | Otomatik hareket tanima ve tekrar sayimi"))
        controls = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Manuel sayac", "Otomatik tanima ve sayac"])
        self.exercises = QComboBox()
        catalog = json.loads((root / "configs/exercises.json").read_text(encoding="utf-8"))
        self.profiles = {ex['id']:ex for ex in catalog['exercises']}
        self.runtime = json.loads((root / 'configs/runtime.json').read_text(encoding='utf-8'))
        self.preparation = None
        self.ghost_reference = None
        self.last_packet_time = None
        self.last_preparation_state = None
        self.preparation_resets = 0
        self.ghost_display_updates = 0
        self.ready_display_updates = 0
        self.paused_display_updates = 0
        self.analysis_revision = 0
        self.last_analysis = None
        self.last_session_summary = None
        self.last_worker_frames = 0
        self.last_worker_performance = None
        for ex in catalog["exercises"]:
            self.exercises.addItem(f'{ex["id"]} · {ex["turkish_name"]}', ex["id"])
        self.mode.currentIndexChanged.connect(lambda index: (self.exercises.setEnabled(index == 0), self.exercises.setVisible(index == 0)))
        self.camera = QSpinBox()
        self.camera.setRange(0, 9)
        self.camera.setPrefix("Kamera ")
        for control in (self.mode, self.exercises, self.camera):
            controls.addWidget(control)
        layout.addLayout(controls)
        actions = QHBoxLayout()
        self.start_button = QPushButton("Kamerayı başlat")
        self.video_button = QPushButton("Hazır video aç")
        self.stop_button = QPushButton("Durdur")
        self.stop_button.setEnabled(False)
        self.start_button.clicked.connect(lambda: self.start(self.camera.value()))
        self.video_button.clicked.connect(self.open_video)
        self.stop_button.clicked.connect(self.stop)
        for button in (self.start_button, self.video_button, self.stop_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.preview = QLabel("Kamerayı başlat veya mevcut bir veri seti videosu aç.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 400)
        self.preview.setStyleSheet("background:#080f1b; border:1px solid #334155; border-radius:12px")
        layout.addWidget(self.preview, 1)
        self.status = QLabel("Hazır • Kamera kaydı yapılmaz.")
        self.metrics = QLabel("Pose: — | Gecikme: — | İşlenen görüntü: —")
        self.pending = QLabel("Hareketi tanir ve tam tekrarlarini sayar. Kamera kaydi yapilmaz.")
        self.guidance = QLabel()
        self.guidance.setWordWrap(True)
        layout.addWidget(self.guidance)
        self.analysis_status = QLabel('')
        self.analysis_status.setWordWrap(True)
        layout.addWidget(self.analysis_status)



        self.source_result_status = QLabel('')
        self.source_result_status.setWordWrap(True)
        self.source_result_status.hide()
        self.source_result_status.setStyleSheet('color:#bae6fd')
        layout.addWidget(self.source_result_status)
        self.pending.setWordWrap(True)
        for label in (self.status, self.metrics, self.pending):
            layout.addWidget(label)
        self.background_status = QLabel()
        self.background_status.setWordWrap(True)
        self.background_status.setStyleSheet('color:#94a3b8; font-size:12px')
        layout.addWidget(self.background_status)
        self.last_background_error = None
        self.background_timer = QTimer(self)
        self.background_timer.timeout.connect(self.refresh_background_status)
        self.background_timer.start(3000)
        self.refresh_background_status()
        self.pending.setText("Kadraj hazir olunca tam cevrim sayimi baslar.")
        self.mode.currentIndexChanged.connect(self.reset_preparation)
        self.exercises.currentIndexChanged.connect(self.reset_preparation)
        self.mode.setCurrentIndex(1)
        self.reset_preparation()
        self.setStyleSheet("QWidget {background:#101827; color:#e2e8f0; font-size:14px} "
                           "QPushButton,QComboBox,QSpinBox {padding:9px; background:#203047; border-radius:6px} "
                           "QPushButton:disabled {color:#718096}")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)

    def refresh_background_status(self):
        try:
            text = background_status(self.root)
            self.last_background_error = None
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            if str(exc) != self.last_background_error:
                logging.warning('Background job status cannot be read: %s', exc)
                self.last_background_error = str(exc)
            text = 'Arka plan işlem durumu okunamadı; kayıtlar kontrol edilmeli.'
        self.background_status.setText(text)
        self.background_status.setVisible(bool(text))

    def reset_preparation(self, *_, clear_source_result=True):
        if clear_source_result:
            self.source_revision+=1
            self.source_playback_complete=False
            self.pending_source_result=None
            self.last_source_result=None
            self.source_result_status.clear()
            for job in self.source_jobs:job.requestInterruption()
        self.preparation_resets += 1
        self.last_packet_time = None
        self.last_preparation_state = None
        self.ghost_reference = None
        self.last_analysis = None
        self.analysis_status.clear()

        self.preview.clear()
        if self.worker is not None and hasattr(self.worker,'set_analysis_context'):
            self.analysis_revision=self.worker.set_analysis_context(self.mode.currentIndex(),self.exercises.currentData())
        if self.mode.currentIndex() != 0:
            self.preparation = None
            self.guidance.setText('Tam vucudun kamerada gorunsun; tanima kararlilasinca sayim baslar.')
            self.pending.setText('Otomatik hareket tanima ve sayac hazir.')
            return
        self.pending.setText('Kadraj hazirligi ve geri sayim bekleniyor.')
        profile = self.profiles[self.exercises.currentData()]
        self.preparation = PreparationFlow(profile, self.runtime['ready_stability_s'], self.runtime['countdown_s'])
        try:
            self.ghost_reference = load_ghost(self.root,profile)
        except (ValueError, OSError, KeyError) as exc:
            self.status.setText('Referans yüklenemedi: '+str(exc))
        self.show_preparation(self.preparation.state)

    def show_preparation(self, state):
        self.last_preparation_state = state
        if state.phase == 'ready':message='Hazir | Tam cevrim sayimi aktif.'
        elif state.phase == 'countdown':message=f'Hazirlan: {state.countdown}'
        elif state.phase == 'stabilizing':message='Kadraj uygun | Konumunu koru.'
        elif state.missing_joints:message='Gerekli eklemleri kameraya goster.'
        else:message='Kisi ve gerekli eklemler kadrajda gorunmeli.'
        self.guidance.setText(message)
        self.guidance.setStyleSheet('color:#6ee7b7' if state.phase=='ready' else 'color:#fbbf24')

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Mevcut video seç", str(self.root / "data/raw"),
                                            "Video (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self.start(path)

    def show_analysis(self,snapshot,*,finished=False):
        self.last_analysis=snapshot
        self.pending.setText(snapshot.notice)
        prefix='Seans ozeti | ' if finished else ''
        if snapshot.counter is not None:
            c=snapshot.counter
            text=prefix+f"Toplam tekrar: {c['total']}"
            eid=c.get('exercise_id')
            if eid in self.profiles:
                text+=f" | {self.profiles[eid]['turkish_name']}"
                if 'active_total' in c:text+=f" : {c['active_total']}"
            totals=c.get('per_exercise',{})
            if any(totals.values()):
                text+='\n'+' | '.join(f"{self.profiles[e]['turkish_name']}: {n}" for e,n in totals.items() if n)
            self.analysis_status.setText(text)
            self.analysis_status.setStyleSheet('font-size:21px; font-weight:600; color:#6ee7b7')
        else:self.analysis_status.clear()

    def start(self, source):
        if self.worker is not None:
            return
        self.status.setText("Başlatılıyor…")
        self.stopping = False
        self.session_displayed = 0
        self.first_display = None
        self.errors.clear()
        self.inference_times.clear()
        self.preview.clear()
        self.reset_preparation()
        self.worker = CaptureWorker(source, self.model_path, self)
        self.analysis_revision=self.worker.set_analysis_context(self.mode.currentIndex(),self.exercises.currentData())
        self.last_session_summary=None
        self.worker.problem.connect(self.on_error)
        self.worker.status.connect(self.status.setText)
        self.worker.finished.connect(self.on_finished)
        self.start_button.setEnabled(False)
        self.video_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.camera.setEnabled(False)
        self.worker.start()

    def on_error(self, message):
        self.errors.append(message)
        self.stopping = True
        for job in self.source_jobs:job.requestInterruption()

        self.preview.clear()
        if self.preparation is not None:
            self.show_preparation(self.preparation.update(None,perf_counter(),world_valid=False))
        self.status.setText(f"Ölçüm durdu: {message}")

    def stop(self):
        for job in self.source_jobs:job.requestInterruption()
        if self.worker is not None:
            self.stopping = True

            self.preview.clear()
            if self.preparation is not None:
                self.show_preparation(self.preparation.update(None,perf_counter(),world_valid=False))
            self.status.setText("Durduruluyor…")
            self.stop_button.setEnabled(False)
            self.worker.requestInterruption()

    def on_finished(self):
        final=None
        completed=False
        if self.worker is not None:
            completed=bool(getattr(self.worker,'source_completed',False) and not self.stopping and not self.errors)
            self.refresh()  # Consume the last packet before freeing the worker.
            final=self.worker.final_analysis
            self.last_worker_frames=self.worker.processed_frames
            self.last_worker_performance=getattr(self.worker,'performance',None)
            self.worker.deleteLater()
            self.worker = None
        self.stopping = False
        self.reset_preparation(clear_source_result=not completed)
        if completed:
            self.source_playback_complete=True
        if final is not None and final.revision==self.analysis_revision:
            self.last_session_summary=final
            self.show_analysis(final,finished=True)
        self.start_button.setEnabled(True)
        self.video_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.camera.setEnabled(True)
        if self.closing:
            self.close()
        elif not self.errors:
            self.status.setText("Durduruldu • Yeniden başlatabilirsin.")

    def refresh(self):
        self.heartbeat += 1
        if self.worker is None:
            return
        packet = self.worker.take_latest()
        if packet is None:
            now = perf_counter()
            if self.preparation is not None and self.last_packet_time is not None and now-self.last_packet_time>0.5:
                self.show_preparation(self.preparation.update(None,now,world_valid=False))

                self.preview.clear()
            if self.mode.currentIndex()==2 and self.last_packet_time is not None and now-self.last_packet_time>0.5:
                self.guidance.setText('Görüntü güncellenmiyor • Duruş kararı ve süre ekranı duraklatıldı.')
            return
        now = perf_counter()
        self.displayed_frames += 1
        self.session_displayed += 1
        self.first_display = self.first_display or now
        self.last_display = now
        self.inference_times.append(packet.inference_ms)
        frame = packet.bgr.copy()
        points = packet.image_landmarks
        valid = visible_landmarks(points)
        self.last_packet_time = now
        snapshot=packet.analysis
        fresh=now-packet.completed_at<=0.5 and not self.stopping
        context_matches=snapshot is not None and snapshot.revision==self.analysis_revision
        if fresh and context_matches:
            self.show_analysis(snapshot)
        if self.preparation is not None:
            world_valid = bool(packet.features is not None and packet.features.normalization_valid)
            state = (snapshot.preparation if fresh and context_matches and snapshot.preparation is not None else
                     self.preparation.update(points if fresh and snapshot is None else None,now,world_valid=world_valid and fresh and snapshot is None))
            self.show_preparation(state)
            self.ready_display_updates += state.phase == 'ready'
            self.paused_display_updates += state.phase == 'paused'
            if state.show_ghost:
                draw_ghost(frame,self.ghost_reference)
                self.ghost_display_updates += self.ghost_reference is not None
        elif self.mode.currentIndex()==2 and fresh and context_matches:
            self.guidance.setText('Yandan otur; baş, omuz ve kalçan görünür olsun. Duruş sonucu deneysel, tıbbi tanı değildir.')
        if points is not None:
            self.pose_frames += 1
            draw_skeleton(frame,points,valid)
            pose_status = f"33 nokta • {int(valid.sum())} görünür"
        else:
            pose_status = "Kişi algılanmadı / ölçülemiyor"
        # Mirror display only; inference and world coordinates stay unmirrored.
        if isinstance(self.worker.source, int):
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimage = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(qimage).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        elapsed = now - self.first_display
        fps = (self.session_displayed - 1) / elapsed if elapsed else 0
        age_ms = packet.pipeline_ms + (now - packet.completed_at) * 1000
        self.metrics.setText(f"Pose: {pose_status} | Pose {packet.inference_ms:.0f} ms | "
                             f"İşleme+gösterim {age_ms:.0f} ms | Gösterilen {fps:.1f} FPS")
        h,w = frame.shape[:2]
        self.metrics.setToolTip(f"Gerçek kare boyutu: {w}×{h}. Görünürlük eşiği aday 0,7.")

    def smoke_report(self):
        return {"displayed_frames": self.displayed_frames, "pose_frames": self.pose_frames,
                "gui_timer_ticks": self.heartbeat, "errors": self.errors,
                "pose_p50_ms": float(np.median(self.inference_times)) if self.inference_times else None,
                "pose_p95_ms": float(np.percentile(self.inference_times,95)) if self.inference_times else None,
                "pose_model": self.model_path.name,
                "display_mode": "simple_pose33",
                "preparation_phase": self.last_preparation_state.phase if self.last_preparation_state else None,
                "ghost_available": self.ghost_reference is not None,
                "manual_framing_flow": True,
                "ghost_display_updates": self.ghost_display_updates,
                "ready_display_updates": self.ready_display_updates,
                "paused_display_updates": self.paused_display_updates,
                "exercise_classifier_available": True, "form_assessment_enabled": False, "camera_recording": False,
                "worker_processed_frames": self.worker.processed_frames if self.worker is not None else self.last_worker_frames,
                "worker_performance": getattr(self.worker,'performance',None) if self.worker is not None else self.last_worker_performance,
                "analysis_runs_on_every_processed_frame": True,
                "last_counter": self.last_analysis.counter if self.last_analysis else None,
                "last_source_video_result": self.last_source_result,
                "last_posture": self.last_analysis.posture if self.last_analysis else None}

    def closeEvent(self, event):
        if self.worker is not None or self.source_jobs:
            self.closing = True
            for job in self.source_jobs:job.requestInterruption()
            self.stop()
            event.ignore()
        else:
            self.background_timer.stop()
            event.accept()
