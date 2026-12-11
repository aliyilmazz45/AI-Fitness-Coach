"""Local source-derived static guide, separate from the user's live coordinates."""
import json
from pathlib import Path
import cv2
import numpy as np
from ai_fitness_coach.ui.skeleton import BODY, FEET, HANDS


def load_ghost(root, profile):
    asset = profile.get("ghost_asset")
    if not asset: return None
    path = (Path(root) / asset).resolve()
    if not path.is_relative_to((Path(root) / "assets/ghosts").resolve()):
        raise ValueError("Ghost assets must stay in the local ghosts directory")
    if not path.exists(): return None
    data = json.loads(path.read_text(encoding="utf-8"))
    xy, valid = np.asarray(data["xy"], dtype=np.float32), np.asarray(data["valid"], dtype=bool)
    if (data["schema"] != "ghost_reference_v1" or data["exercise_id"] != profile["id"]
            or data["coordinate_space"] != "reference_canvas_xy"
            or xy.shape != (33,2) or valid.shape != (33,) or not np.isfinite(xy).all()
            or np.abs(xy).max() > 0.501):
        raise ValueError("Invalid/mismatched ghost reference")
    return xy, valid


def draw_ghost(frame, reference):
    if reference is None: return
    points, valid = reference
    h,w = frame.shape[:2]
    xy = np.rint(points * (0.78 * min(w,h)) + [w/2,h/2]).astype(int)
    layer = frame.copy()
    for a,b in BODY+FEET+HANDS:
        if valid[a] and valid[b]: cv2.line(layer,tuple(xy[a]),tuple(xy[b]),(240,190,180),5,cv2.LINE_AA)
    for i in range(11,33):
        if valid[i]: cv2.circle(layer,tuple(xy[i]),5,(245,210,200),-1,cv2.LINE_AA)
    cv2.addWeighted(layer,0.38,frame,0.62,0,dst=frame)
