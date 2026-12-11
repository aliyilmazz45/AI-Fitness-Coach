"""Draw the original 33-point pose directly, retaining the current foot styling."""
import cv2
import numpy as np

BODY = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),
        (23,24),(23,25),(25,27),(24,26),(26,28)]
HANDS = [(15,17),(15,19),(15,21),(17,19),(16,18),(16,20),(16,22),(18,20)]
FACE = [(0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10)]
FEET = [(27,29),(29,31),(27,31),(28,30),(30,32),(28,32)]


def visible_landmarks(points, threshold=0.7):
    if points is None:
        return np.zeros(33,dtype=bool)
    return (np.isfinite(points).all(axis=1) & (points[:,3] >= threshold)
            & (points[:,0] >= 0) & (points[:,0] <= 1)
            & (points[:,1] >= 0) & (points[:,1] <= 1))


def draw_skeleton(frame, points, valid):
    """Never shift ears, invent points, or reuse a previous frame's coordinates."""
    if points is None:
        return
    height,width = frame.shape[:2]
    xy = [(int(p[0]*width),int(p[1]*height)) if np.isfinite(p[:2]).all() else (0,0)
          for p in points]
    for edges,color in ((BODY + HANDS + FACE,(150,230,60)),(FEET,(240,190,60))):
        for a,b in edges:
            if valid[a] and valid[b]:
                cv2.line(frame,xy[a],xy[b],color,2,cv2.LINE_AA)
    for i,point in enumerate(xy):
        if valid[i]:
            cv2.circle(frame,point,3 if i >= 27 else 4,(100,255,180),-1,cv2.LINE_AA)


def draw_form_highlight(frame, points, valid, joint_names):
    """Overlay only supported visible error joints; no inferred positions."""
    from ai_fitness_coach.features.quality import JOINT_INDEX
    if points is None:
        return
    indices = {JOINT_INDEX[n] for n in joint_names}
    height, width = frame.shape[:2]
    visible = {i for i in indices if valid[i] and np.isfinite(points[i]).all()
               and (points[i,:2] >= 0).all() and (points[i,:2] <= 1).all()}
    xy = {i:(int(points[i,0]*width),int(points[i,1]*height)) for i in visible}
    for a,b in BODY + HANDS + FACE + FEET:
        if a in visible and b in visible:
            cv2.line(frame,xy[a],xy[b],(60,60,255),4,cv2.LINE_AA)
    for i in visible:
        cv2.circle(frame,xy[i],7,(60,60,255),2,cv2.LINE_AA)
