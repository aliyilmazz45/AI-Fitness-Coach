"""Console-owned recovery: reuse completed videos, then run the frozen model chain.

Launch from Egitimi_Devam_Ettir.cmd outside the assistant's temporary terminal.
No task registration, administrator privileges or process-detachment tricks.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ai_fitness_coach.analysis.job_health import inspect_job
from ai_fitness_coach.data.pose_cache import cache_lock, sha256

OUT = ROOT / 'results/current13_lifecycle'
RUNTIME = ROOT / '.venv/Scripts/python.exe'


def training_python():
    override = os.environ.get('FITNESS_TRAINING_PYTHON')
    pointer = ROOT / 'results/current13_pipeline/latest.json'
    prior = json.loads(pointer.read_text()).get('training_python') if pointer.exists() else None
    candidate = override or prior or shutil.which('python')
    if not candidate or not Path(candidate).is_file():
        raise RuntimeError('Training Python is missing; set FITNESS_TRAINING_PYTHON')
    return Path(candidate)


def environment_preflight():
    training = training_python()
    probes = [('runtime', RUNTIME, 'import cv2,mediapipe,numpy; print(mediapipe.__version__,cv2.__version__,numpy.__version__)'),
              ('training', training, 'import torch,numpy,sklearn; print(torch.__version__,numpy.__version__,sklearn.__version__)')]
    versions = {}
    for name, executable, code in probes:
        if not executable.is_file(): raise RuntimeError('Missing interpreter: ' + str(executable))
        result = subprocess.run([str(executable), '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise RuntimeError(name + ' dependencies unavailable: ' + result.stderr.strip())
        versions[name] = dict(python=str(executable), versions=result.stdout.strip())
    model = ROOT / 'models/pose_landmarker_full.task'
    if not model.is_file(): raise RuntimeError('Full pose model is missing')
    raw = inspect_job(ROOT / 'results/rehab26_current_rgb')['report']
    if raw and raw.get('extractor', {}).get('model_sha256') and sha256(model) != raw['extractor']['model_sha256']:
        raise RuntimeError('Full pose model changed since the existing cache run')
    return dict(training_python=str(training), probes=versions, full_pose_model_sha256=sha256(model))


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def completed_artifacts(pipeline):
    if not pipeline or pipeline.get('status') != 'complete_conditional_current13_package_not_live_acceptance':
        return dict(verified=False, reports_ready=False)
    try:
        path = ROOT / pipeline['model_summary_path']
        summary = json.loads(path.read_text())
        proof = json.loads(path.with_name('verification.json').read_text())
        architecture = summary['architectures'][summary['selected_architecture']]
        verified = (sha256(path) == pipeline['model_summary_sha256'] == proof['summary_sha256']
                    and proof['passed'] is True and proof['scaler_TRAIN_refit_reproduced'] is True
                    and summary['selected_checkpoint'] == architecture['checkpoint']
                    and sha256(ROOT / architecture['checkpoint']) == architecture['checkpoint_sha256']
                    and summary['runtime_activation_allowed'] is False and summary['final_test_evaluated'] is False
                    and all(sha256(ROOT / p) == h for p, h in pipeline['frozen_provenance_sha256'].items()))
        reports_ready = all(p.is_file() for p in [path.with_name('report.md'), path.with_name('report.html'), ROOT / 'docs/CURRENT13_RESULTS.md'])
        return dict(verified=verified, reports_ready=verified and reports_ready)
    except (OSError, ValueError, KeyError, TypeError):
        return dict(verified=False, reports_ready=False)


def recovery_plan():
    raw = inspect_job(ROOT / 'results/rehab26_current_rgb')
    pipeline = inspect_job(ROOT / 'results/current13_pipeline')
    lifecycle = inspect_job(OUT)
    if lifecycle['writer_active'] or pipeline['writer_active']:
        return dict(action='keep_existing_writer', raw=raw, pipeline=pipeline)
    if raw['writer_active']:
        return dict(action='wait_for_existing_TRAIN', raw=raw, pipeline=pipeline)
    completed = completed_artifacts(pipeline['report'])
    if completed['verified']:
        return dict(action='already_complete' if completed['reports_ready'] else 'finish_reports', raw=raw, pipeline=pipeline)
    complete = raw['report'] and raw['report']['status'] == 'complete_TRAIN_preprocessing_not_training_approval' and raw['report']['completed_videos'] == 27
    return dict(action='continue_pipeline' if complete else 'resume_TRAIN_then_pipeline', raw=raw, pipeline=pipeline)


def run():
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    folder = OUT / run_id
    plan = recovery_plan()
    if plan['action'] == 'keep_existing_writer':
        print('Mevcut bir yazici aktif. Ikinci is baslatilmadi.', flush=True)
        return 0
    if plan['action'] == 'already_complete':
        print('Dogrulanmis model paketi zaten tamamlanmis. Yeniden egitim baslatilmadi.', flush=True)
        return 0
    config_path = ROOT / 'configs/current13_pipeline.json'
    config = json.loads(config_path.read_text())
    original_protocol_sha256 = sha256(config_path)
    state = dict(run_id=run_id, status='running', stage='startup', launch_owner='user_Windows_console',
                 started_at_utc=datetime.now(timezone.utc).isoformat(), child_pid=None, completed_stages=[],
                 original_plan=plan['action'], resumed_from_run=plan['raw']['report']['run_id'] if plan['raw']['report'] else None,
                 runtime_activation_allowed=False, final_test_evaluated=False)
    started = time.monotonic()

    def save():
        state['elapsed_s'] = round(time.monotonic() - started, 2)
        atomic(folder / 'summary.json', state)
        atomic(OUT / 'latest.json', state)

    def execute(stage, executable, script, *arguments):
        if (OUT / 'STOP').exists(): raise RuntimeError('Lifecycle STOP is present')
        state['stage'] = stage
        log_path = folder / (stage + '.log')
        print('Asama:', stage, '| Kayit:', log_path, flush=True)
        with log_path.open('wb') as log:
            child = subprocess.Popen([str(executable), '-u', '-X', 'utf8', script, *arguments], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            state['child_pid'] = child.pid
            save()
            try:
                while child.poll() is None:
                    if (OUT / 'STOP').exists():
                        stop = ROOT / ('results/rehab26_current_rgb/STOP' if stage == 'TRAIN_RGB' else 'results/current13_pipeline/STOP')
                        stop.touch(exist_ok=True)
                    save()
                    time.sleep(5)
            except KeyboardInterrupt:
                stop = ROOT / ('results/rehab26_current_rgb/STOP' if stage == 'TRAIN_RGB' else 'results/current13_pipeline/STOP')
                stop.touch(exist_ok=True)
                print('Durma istegi iletildi; yazicinin kapanmasi bekleniyor.', flush=True)
                child.wait()
                raise
        state['child_pid'] = None
        if child.returncode:
            raise RuntimeError(f'{stage} returncode={child.returncode}; log={log_path}')
        state['completed_stages'].append(dict(stage=stage, log=log_path.relative_to(ROOT).as_posix(), sha256=sha256(log_path)))
        save()

    with cache_lock(OUT):
        folder.mkdir(parents=True, exist_ok=True)
        atomic(folder / 'recovery_plan.json', plan)
        (folder / 'original_protocol.json').write_bytes(config_path.read_bytes())
        try:
            state['stage'] = 'environment_preflight'
            save()
            environment = environment_preflight()
            state['environment'] = environment
            training = Path(environment['training_python'])
            save()
            if plan['action'] == 'finish_reports':
                execute('verify_existing_model', training, 'scripts/verify_current13.py')
                execute('restore_reports', training, 'scripts/report_current13.py')
                state.update(status='complete', stage='finished')
                return 0
            if plan['action'] == 'wait_for_existing_TRAIN':
                state['stage'] = 'wait_for_existing_TRAIN'
                print('Mevcut TRAIN yazicisi bekleniyor; ikinci yazici baslatilmadi.', flush=True)
                while True:
                    if (OUT / 'STOP').exists(): raise RuntimeError('Stopped waiting for independently owned TRAIN writer')
                    if time.monotonic() - started > config.get('pipeline_wait_budget_s', 64800):
                        raise TimeoutError('Existing writer wait budget reached')
                    observed = inspect_job(ROOT / 'results/rehab26_current_rgb')
                    state['observed_TRAIN_completed_videos'] = observed['report'].get('completed_videos', 0)
                    save()
                    if not observed['writer_active']:
                        complete = observed['report']['status'] == 'complete_TRAIN_preprocessing_not_training_approval' and observed['report']['completed_videos'] == 27
                        if not complete:
                            execute('TRAIN_RGB', RUNTIME, 'scripts/prepare_rehab26_rgb.py')
                        break
                    time.sleep(5)
            if plan['action'] == 'resume_TRAIN_then_pipeline':
                execute('TRAIN_RGB', RUNTIME, 'scripts/prepare_rehab26_rgb.py')
            raw = inspect_job(ROOT / 'results/rehab26_current_rgb')
            if raw['report']['status'] != 'complete_TRAIN_preprocessing_not_training_approval' or raw['report']['completed_videos'] != 27:
                raise RuntimeError('TRAIN RGB has not completed 27 videos')
            # The new extraction run keeps the data/splits unchanged; only the
            # upstream run identity changes. Record original + updated protocol.
            if sha256(config_path) != original_protocol_sha256:
                raise RuntimeError('Protocol changed during extraction; inspect before updating run identity')
            if config['train_rgb_run'] != raw['report']['run_id']:
                config['train_rgb_run'] = raw['report']['run_id']
                atomic(config_path, config)
            (folder / 'resumed_protocol.json').write_bytes(config_path.read_bytes())
            execute('validation_plan', RUNTIME, 'scripts/prepare_rehab26_validation_rgb.py', '--plan-only')
            execute('alignment_resolution', RUNTIME, 'scripts/resolve_rehab26_alignment.py')
            execute('automatic_model_pipeline', RUNTIME, 'scripts/run_current13_pipeline.py', '--training-python', str(training))
            state.update(status='complete', stage='finished')
            code = 0
        except (Exception, KeyboardInterrupt) as exc:
            state.update(status='stopped_or_failed', error_type=type(exc).__name__, error=str(exc))
            print('Islem durdu:', str(exc), flush=True)
            code = 1
        finally:
            save()
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.run:
        raise SystemExit(run())
    if args.preflight:
        print(json.dumps(environment_preflight(), indent=2))
        raise SystemExit(0)
    plan = recovery_plan()
    print(json.dumps(dict(action=plan['action'], raw_state=plan['raw']['observed_status'],
                         completed_videos=plan['raw']['report']['completed_videos'] if plan['raw']['report'] else 0,
                         pipeline_state=plan['pipeline']['observed_status']), indent=2))
