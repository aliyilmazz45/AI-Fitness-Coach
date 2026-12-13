"""Launch the local camera / pose prototype without modifying global Python."""
import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, help="Existing video; no camera recording")
    parser.add_argument("--camera", type=int, help="Start camera immediately; never records")
    parser.add_argument("--model", type=Path, default=ROOT / "models/pose_landmarker_full.task")
    parser.add_argument("--smoke-seconds", type=float, default=0)
    parser.add_argument("--report", type=Path)
    parser.add_argument('--screenshot', type=Path, help='Save the latest live UI image during existing-video replay')
    parser.add_argument('--exercise',choices=[f'E{i:02d}' for i in range(1,14)],default='E01')
    parser.add_argument('--quit-after-video',action='store_true',help='Close after natural video EOF and source model completion')
    parser.add_argument("--mode",choices=['manual','automatic'],default='automatic',
                        help='Initial application mode; no camera recording')
    args = parser.parse_args()
    if args.video and args.camera is not None:
        parser.error("Choose --video or --camera, not both")
    if args.quit_after_video and not args.video:parser.error('--quit-after-video requires --video')
    logging.basicConfig(level=logging.INFO)
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from ai_fitness_coach.ui.window import CoachWindow
    app = QApplication(sys.argv[:1])
    window = CoachWindow(ROOT, args.model)
    window.mode.setCurrentIndex(['manual','automatic','posture'].index(args.mode))
    window.exercises.setCurrentIndex(int(args.exercise[1:])-1)
    window.show()
    if args.screenshot:
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        shot_timer = QTimer(window)
        def save_live_image():
            if window.worker is not None and window.pose_frames > 0:
                window.grab().save(str(args.screenshot))
        shot_timer.timeout.connect(save_live_image)
        shot_timer.start(500)
    if args.video:
        QTimer.singleShot(0, lambda: window.start(str(args.video.resolve())))
    elif args.camera is not None:
        QTimer.singleShot(0, lambda: window.start(args.camera))
    if args.smoke_seconds:
        QTimer.singleShot(int(args.smoke_seconds * 1000), window.close)
    if args.quit_after_video:
        finish_timer=QTimer(window)
        finish_timer.timeout.connect(lambda:window.close() if window.last_worker_frames>0 and window.worker is None and not window.source_jobs else None)
        finish_timer.start(200)
    code = app.exec()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(window.smoke_report(), indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
