"""Continue extraction -> source validation -> all13 assembly -> model comparison.

Runs stages without another chat prompt. Never publishes/activates the candidate,
reads the closed test set, or silently resumes a failed extraction writer.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ai_fitness_coach.data.pose_cache import sha256, cache_lock

OUT = ROOT / 'results/current13_pipeline'
FILES = ['configs/current13_pipeline.json', 'scripts/run_current13_pipeline.py',
         'scripts/prepare_rehab26_validation_rgb.py', 'scripts/prepare_rehab26_rgb.py',
         'scripts/prepare_current13.py', 'scripts/train_current13.py',
         'scripts/verify_current13.py',
         'scripts/report_current13.py',
         'src/ai_fitness_coach/data/current13.py', 'src/ai_fitness_coach/inference/current13.py',
         'src/ai_fitness_coach/training/bags.py', 'src/ai_fitness_coach/training/models.py',
         'src/ai_fitness_coach/features/scaling.py', 'scripts/train_temporal_bags.py',
         'scripts/train_temporal.py', 'data/manifests/rehab26_rgb_videos.csv',
         'data/raw/rehab26/metadata/Segmentation.csv', 'data/raw/rehab26/metadata/Segmentation.txt',
         'results/g6_group_review/source_local_proposals.csv']


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def train_ready(report, expected_run):
    if report['run_id'] != expected_run:
        raise ValueError('Unexpected TRAIN run changed; inspect before continuing')
    if report['status'] in {'failed_resumable', 'stopped_resumable'}:
        raise ValueError('TRAIN writer stopped: ' + report.get('error', report['status']))
    return report['status'] == 'complete_TRAIN_preprocessing_not_training_approval' and report['completed_videos'] == 27


def run(training_python):
    config = json.loads((ROOT / FILES[0]).read_text())
    training_python = str(Path(training_python).resolve())
    probe = subprocess.run([training_python, '-c', 'import torch; print(torch.__version__)'],
                           cwd=ROOT, capture_output=True, text=True, timeout=60)
    if probe.returncode:
        raise RuntimeError('Training Python cannot import Torch: ' + probe.stderr)
    runtime_python = ROOT / '.venv/Scripts/python.exe'
    frozen_files = FILES + [config['seven_index'], config['rehab24_core_index'],
        'results/rehab26_alignment_resolution/latest.json',
        'src/ai_fitness_coach/data/bags.py', 'src/ai_fitness_coach/data/repetition_core.py',
        'src/ai_fitness_coach/data/training.py', 'src/ai_fitness_coach/features/world.py',
        'src/ai_fitness_coach/features/batch.py', 'configs/features.json', 'configs/exercises.json']
    provenance = {p: sha256(ROOT / p) for p in frozen_files}
    registry_hash = sha256(ROOT / 'results/source_model_registry.json')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    folder = OUT / run_id
    started = time.monotonic()
    state = dict(run_id=run_id, status='running', stage='wait_for_TRAIN_RGB', stages=[],
                 frozen_provenance_sha256=provenance, training_python=training_python,
                 training_torch=probe.stdout.strip(), source_registry_sha256=registry_hash,
                 runtime_activation_allowed=False, final_test_evaluated=False,
                 global_person_independence_verified=False)

    def save():
        state['elapsed_s'] = round(time.monotonic() - started, 3)
        atomic(folder / 'summary.json', state)
        atomic(OUT / 'latest.json', state)

    def verify_frozen():
        if any(sha256(ROOT / p) != h for p, h in provenance.items()):
            raise RuntimeError('Pipeline code/config changed after launch; refusing mixed provenance')
        if sha256(ROOT / 'results/source_model_registry.json') != registry_hash:
            raise RuntimeError('Source registry changed; candidate pipeline cannot overwrite it')

    def check_stop():
        if (OUT / 'STOP').exists():
            raise RuntimeError('Pipeline STOP requested; no later stage started')
        if time.monotonic() - started > config['pipeline_wait_budget_s']:
            raise TimeoutError('Pipeline time budget reached')

    def stage(name, command):
        verify_frozen(); check_stop()
        state['stage'] = name
        item = dict(name=name, status='running', command=[str(p) for p in command])
        state['stages'].append(item); save()
        log = folder / (name + '.log')
        with log.open('wb') as stream:
            child = subprocess.Popen([str(p) for p in command], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            while child.poll() is None:
                try:
                    check_stop()
                except Exception:
                    # The extractor observes STOP between frames; training observes it between epochs.
                    # Keep ownership until the child exits, rather than abandoning an active writer.
                    (OUT / 'STOP').touch(exist_ok=True)
                    child.wait(timeout=600)
                    raise
                save(); time.sleep(5)
        item.update(status='complete' if child.returncode == 0 else 'failed', returncode=child.returncode,
                    log=log.relative_to(ROOT).as_posix(), log_sha256=sha256(log))
        save()
        if child.returncode:
            raise RuntimeError(name + ' failed; inspect ' + str(log.relative_to(ROOT)))

    with cache_lock(OUT):
        save()
        try:
            while True:
                check_stop(); verify_frozen()
                report = json.loads((ROOT / 'results/rehab26_current_rgb/latest.json').read_text())
                state['TRAIN_completed_videos'] = report['completed_videos']
                state['TRAIN_completed_native_frames'] = report['completed_native_frames']
                save()
                if train_ready(report, config['train_rgb_run']): break
                time.sleep(15)  # Background supervisor; no chat/tool wait is blocked.
            validation = ROOT / 'results/rehab26_validation_rgb/latest.json'
            if not validation.exists() or json.loads(validation.read_text())['status'] != 'complete_source_validation_preprocessing_not_model_acceptance':
                stage('validation_RGB', [runtime_python, '-u', '-X', 'utf8', 'scripts/prepare_rehab26_validation_rgb.py'])
            else:
                prior = json.loads(validation.read_text())
                for p, h in prior['provenance_sha256'].items():
                    if sha256(ROOT / p) != h: raise RuntimeError('Previous validation preprocessing changed')
            stage('assemble_current13', [training_python, '-u', '-X', 'utf8', 'scripts/prepare_current13.py'])
            stage('train_compare_current13', [training_python, '-u', '-X', 'utf8', 'scripts/train_current13.py'])
            stage('verify_current13', [training_python, '-u', '-X', 'utf8', 'scripts/verify_current13.py'])
            stage('report_current13', [training_python, '-u', '-X', 'utf8', 'scripts/report_current13.py'])
            pointer = json.loads((ROOT / 'results/current13_training/latest.json').read_text())
            result_path = ROOT / pointer['summary_path']
            result = json.loads(result_path.read_text())
            if result['runtime_activation_allowed'] is not False or result['final_test_evaluated'] is not False:
                raise RuntimeError('Candidate training violated its evaluation scope')
            verify_frozen()
            state.update(status='complete_conditional_current13_package_not_live_acceptance', stage='finished',
                         model_summary_path=pointer['summary_path'], model_summary_sha256=sha256(result_path),
                         selected_checkpoint=result['selected_checkpoint'])
            code = 0
        except Exception as exc:
            state.update(status='failed_or_stopped_requires_inspection', error_type=type(exc).__name__, error=str(exc))
            code = 1
        finally:
            save()
    print(json.dumps(state), flush=True)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-python', default=shutil.which('python'))
    args = parser.parse_args()
    if not args.training_python: raise ValueError('Training Python path required')
    raise SystemExit(run(args.training_python))
