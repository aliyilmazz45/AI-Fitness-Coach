"""Offscreen UI smoke for D79: real video -> real worker -> counter/form text + window image."""
import json, os, sys
from pathlib import Path
from time import monotonic, sleep
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtWidgets import QApplication  # noqa: E402
from ai_fitness_coach.ui.window import CoachWindow  # noqa: E402


def main(video, exercise, mode):
    app = QApplication.instance() or QApplication([])
    w = CoachWindow(ROOT, ROOT / "models/pose_landmarker_full.task"); w.resize(1280, 800); w.show()
    w.mode.setCurrentIndex(mode)
    w.exercises.setCurrentIndex(w.exercises.findData(exercise))
    w.start(str(ROOT / video))
    end = monotonic() + 600; shot = None; texts = []
    while monotonic() < end:
        app.processEvents(); sleep(0.005)
        if w.worker is None and w.pose_frames > 0:
            break
        if shot is None and w.pose_frames > 300:
            shot = w.grab(); texts.append(w.analysis_status.text())
    out = ROOT / (sys.argv[4] if len(sys.argv) > 4 else "results/live_coach_d79"); out.mkdir(parents=True, exist_ok=True)
    name = f"ui_{exercise}_mode{mode}"
    if shot is not None:
        shot.save(str(out / f"{name}_mid.png"))
    w.grab().save(str(out / f"{name}_end.png"))
    report = dict(video=video, exercise=exercise, mode=mode, pose_frames=w.pose_frames, errors=w.errors,
                  final_status=w.analysis_status.text(), form_status=w.form_status.text(), notice=w.pending.text(),
                  mid_status=texts[:1], summary=(w.last_session_summary.counter if w.last_session_summary else None))
    (out / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    w.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
