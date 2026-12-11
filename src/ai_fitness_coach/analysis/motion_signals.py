"""Observed motion components, not exercise recognition or calibrated phases.

Estimated world xyz only. Image landmarks are optional bounds/visibility gates.
Body-relative axes avoid treating camera y/z as physical up/forward distances.
"""
from dataclasses import dataclass
import math
import numpy as np

from ai_fitness_coach.features.quality import JOINT_INDEX

SCHEMA = "pose_motion_components_v1"


@dataclass(frozen=True)
class MotionSignal:
    values: dict
    units: dict
    confidence: float
    valid: bool
    reason: str


@dataclass(frozen=True)
class MotionFrame:
    exercise_id: str
    channels: dict
    valid: bool
    reason: str
    image_bounds_checked: bool


def _unit(vector):
    length=float(np.linalg.norm(vector))
    if not math.isfinite(length) or length<=1e-8:raise ValueError('degenerate_geometry')
    return vector/length


def _angle(a,b,c):
    u,v=_unit(a-b),_unit(c-b)
    return math.degrees(math.acos(float(np.clip(np.dot(u,v),-1,1))))


class MotionSignalExtractor:
    def __init__(self, profiles):
        self.profiles = {e['id']:e for e in profiles}
        if set(self.profiles)!={f'E{i:02d}' for i in range(1,14)}:
            raise ValueError('All 13 exercise profiles are required')

    def extract(self, exercise_id, world, *, coordinate_space, image=None,
                image_coordinate_space='image_normalized_xy', tracking_side=None, active_side=None):
        if coordinate_space!='world_xyz':raise ValueError('Expected estimated world_xyz, not image/sensor coordinates')
        if image is not None and image_coordinate_space!='image_normalized_xy':
            raise ValueError('Pixel image bounds require verified dimensions; no guessed normalization')
        profile=self.profiles[exercise_id]
        checked=image is not None
        if world is None:return MotionFrame(exercise_id,{},False,'no_pose',checked)
        world=np.asarray(world,dtype=np.float32)
        if world.shape!=(33,4):raise ValueError('Expected a (33,4) world pose')
        confidence=np.where(np.isfinite(world).all(axis=1),world[:,3],0)
        valid=np.isfinite(world).all(axis=1)&(confidence>=profile['visibility_threshold_candidate'])&(confidence<=1)
        world=world.astype(np.float64)
        if image is not None:
            image=np.asarray(image,dtype=np.float32)
            if image.shape!=(33,4):raise ValueError('Expected a (33,4) normalized image pose')
            valid &= (np.isfinite(image).all(axis=1)&(image[:,3]>=profile['visibility_threshold_candidate'])&(image[:,3]<=1)
                      &(image[:,:2]>=0).all(axis=1)&(image[:,:2]<=1).all(axis=1))
            confidence=np.minimum(confidence,np.where(np.isfinite(image).all(axis=1),image[:,3],0))
        if exercise_id=='E03':routes={'left':'left','right':'right'}
        elif exercise_id in {'E09','E11'}:
            if active_side not in {'left','right'}:
                return MotionFrame(exercise_id,{},False,'active_side_required',checked)
            routes={active_side:active_side}
        elif exercise_id in {'E10','E13'}:
            if active_side not in {None,'right'}:
                return MotionFrame(exercise_id,{},False,'unsupported_source_side',checked)
            routes={'right':'right'}
        elif profile['visibility_policy']=='single_reliable_side':
            if tracking_side not in {'left','right'}:
                return MotionFrame(exercise_id,{},False,'tracking_side_required',checked)
            routes={'motion':tracking_side}
        else:routes={'motion':None}
        channels={}
        for channel,side in routes.items():
            used=set()

            def point(name):
                index=JOINT_INDEX[name]
                if not valid[index]:raise ValueError('unreliable_joint:'+name)
                used.add(index)
                return world[index,:3]

            def angle(a,b,c):return _angle(point(a),point(b),point(c))

            def body_axes(body_side):
                # Lateral pelvis axis plus ipsilateral torso axis; a far shoulder
                # is not fabricated when only the source-supported arm is seen.
                hip_left,hip_right=point('left_hip'),point('right_hip')
                if body_side:
                    up_vector=point(body_side+'_shoulder')-point(body_side+'_hip')
                else:
                    up_vector=(point('left_shoulder')+point('right_shoulder'))/2-(hip_left+hip_right)/2
                torso=float(np.linalg.norm(up_vector));up=_unit(up_vector)
                right=_unit((hip_right-hip_left)-up*np.dot(hip_right-hip_left,up))
                backward=_unit(np.cross(right,up))
                return up,right,backward,torso

            def planar_angle(vector,axis,down,unused_axis):
                x,y=float(np.dot(vector,axis)),float(np.dot(vector,down))
                if math.hypot(x,y)<=1e-8:raise ValueError('degenerate_motion_plane')
                return math.degrees(math.atan2(x,y)),abs(float(np.dot(_unit(vector),unused_axis)))

            values={};units={}
            def add(name,value,unit):values[name]=float(value);units[name]=unit

            try:
                if exercise_id in {'E01','E02','E05','E06','E08'}:
                    names=profile['measurement_joint_sets'][side]
                    for name in names:point(name)
                    if exercise_id=='E01':
                        add('knee_angle_deg',angle(side+'_hip',side+'_knee',side+'_ankle'),'degrees')
                    else:
                        add('elbow_angle_deg',angle(side+'_shoulder',side+'_elbow',side+'_wrist'),'degrees')
                elif exercise_id=='E03':
                    for name in profile['measurement_joint_sets']['bilateral']:point(name)
                    add('elbow_angle_deg',angle(side+'_shoulder',side+'_elbow',side+'_wrist'),'degrees')
                elif exercise_id in {'E04','E12'}:
                    for name in profile['measurement_joint_sets']['bilateral']:point(name)
                    up,_,_,torso=body_axes(None)
                    for arm in ('left','right'):
                        add(arm+'_elbow_deg',angle(arm+'_shoulder',arm+'_elbow',arm+'_wrist'),'degrees')
                        height=float(np.dot(point(arm+'_wrist')-point(arm+'_shoulder'),up))/torso
                        add(arm+'_wrist_height',height,'torso_lengths')
                elif exercise_id=='E07':
                    for name in profile['measurement_joint_sets']['bilateral']:point(name)
                    hip=(point('left_hip')+point('right_hip'))/2
                    knee=(point('left_knee')+point('right_knee'))/2
                    shoulder=(point('left_shoulder')+point('right_shoulder'))/2
                    up=_unit(hip-knee);pelvis=point('right_hip')-point('left_hip')
                    right=_unit(pelvis-up*np.dot(pelvis,up));trunk=shoulder-hip
                    x,y=float(np.dot(trunk,right)),float(np.dot(trunk,up))
                    if math.hypot(x,y)<=1e-8:raise ValueError('degenerate_motion_plane')
                    signed=math.degrees(math.atan2(x,y))
                    add('trunk_lateral_deg',signed,'degrees');add('trunk_lateral_abs_deg',abs(signed),'degrees')
                elif exercise_id=='E09':
                    for name in profile['measurement_joint_sets']['bilateral']:point(name)
                    add('knee_angle_deg',angle(side+'_hip',side+'_knee',side+'_ankle'),'degrees')
                    _,_,backward,torso=body_axes(None)
                    separation=np.dot(point('right_ankle')-point('left_ankle'),-backward)/torso
                    add('right_minus_left_front_foot_offset',separation,'torso_lengths')
                elif exercise_id in {'E10','E11','E13'}:
                    if exercise_id=='E11':
                        for name in profile['measurement_joint_sets'][side]:point(name)
                        joint='knee';origin='hip'
                    else:
                        for name in profile['measurement_joint_sets']['right']:point(name)
                        joint='elbow';origin='shoulder'
                    up,right,backward,_=body_axes(side)
                    vector=point(side+'_'+joint)-point(side+'_'+origin)
                    if exercise_id=='E13':axis,unused=backward,right;name='shoulder_extension_deg'
                    else:axis,unused=right if side=='right' else -right,backward;name='leg_abduction_deg' if exercise_id=='E11' else 'arm_abduction_deg'
                    degrees,out_plane=planar_angle(vector,axis,-up,unused)
                    add(name,degrees,'degrees');add('out_of_plane_ratio',out_plane,'dimensionless')
                else:raise ValueError('unsupported_exercise')
                if not all(math.isfinite(v) for v in values.values()):raise ValueError('nonfinite_geometry')
                channels[channel]=MotionSignal(values,units,float(min(confidence[i] for i in used)),True,'observed')
            except ValueError as exc:
                channels[channel]=MotionSignal({}, {},0.0,False,str(exc))
        good=all(s.valid for s in channels.values())
        return MotionFrame(exercise_id,channels,good,'observed' if good else 'unmeasurable_components',checked)


@dataclass(frozen=True)
class ComponentRange:
    baseline: float
    target: float
    unit: str

    def __post_init__(self):
        if not math.isfinite(self.baseline) or not math.isfinite(self.target) or self.baseline==self.target:
            raise ValueError('A calibrated nonzero component range is required')
        if self.unit not in {'degrees','torso_lengths'}:raise ValueError('Unsupported component calibration unit')


def project_bilateral_phase(signal, ranges, *, baseline_fraction=0.2,target_fraction=0.8):
    """All component baselines/targets must agree; never average arm phases.

    Ranges are externally calibrated values. This helper does not enable profiles.
    """
    if not 0<=baseline_fraction<target_fraction<=1:raise ValueError('Invalid phase fractions')
    required={'left_elbow_deg','right_elbow_deg','left_wrist_height','right_wrist_height'}
    if set(ranges)!=required:raise ValueError('Both elbow and wrist-height calibrations required')
    if not signal.valid:return None
    progress=[]
    for name,calibration in ranges.items():
        expected_unit='degrees' if name.endswith('_deg') else 'torso_lengths'
        if name not in signal.values or signal.units[name]!=calibration.unit or calibration.unit!=expected_unit:
            raise ValueError('Component unit/calibration mismatch')
        if not math.isfinite(signal.values[name]):raise ValueError('Nonfinite component cannot define a phase')
        progress.append((signal.values[name]-calibration.baseline)/(calibration.target-calibration.baseline))
    if all(p<=baseline_fraction for p in progress):return 0.0
    if all(p>=target_fraction for p in progress):return 1.0
    return 0.5
