"""Explicit activation gate: design-stage thresholds never become live counters."""
import json
from pathlib import Path
from ai_fitness_coach.analysis.repetitions import CycleSettings, CounterSession


def load_counter_profiles(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[3]
    data = json.loads((root/'configs/counters.json').read_text(encoding='utf-8'))
    catalog = json.loads((root/'configs/exercises.json').read_text(encoding='utf-8'))
    if data['schema']!='cycle_counter_profiles_v1' or data['scope_version']!='3.0':
        raise ValueError('Unsupported counter registry')
    ids = {e['id'] for e in catalog['exercises']}
    if set(data['profiles'])!=ids or len(ids)!=13:
        raise ValueError('Counter profiles must cover exactly the 13 mandatory exercises')
    for exercise in catalog['exercises']:
        if data['profiles'][exercise['id']]['phase_signal']!=exercise['phase_signal']:
            raise ValueError('Counter/catalog phase signal mismatch')
        if data['profiles'][exercise['id']]['source_counting_policy']!=exercise['counting_policy']:
            raise ValueError('Counter/catalog counting policy mismatch')
    return data


def build_counter_session(registry, exercise_id, *, session_id=None):
    profile = registry['profiles'][exercise_id]
    if (profile['enabled'] is not True or profile['thresholds'] is None
            or profile['signal_adapter_validated'] is not True
            or profile['calibration_status']!='validated'
            or profile.get('signal_unit') not in {'degrees','dimensionless','composite_phase'}):
        raise ValueError('Exercise counter is inactive until signal/threshold calibration is validated')
    settings = CycleSettings(**{**registry['engine_candidate_settings'],**profile.get('engine_overrides',{}),**profile['thresholds']})
    return CounterSession(settings,profile['routing'],profile['channels'],session_id=session_id)
