"""Wait for required Seven caches, then run the complete verified source pipeline.

Uses the existing raw writer; never starts a second pose extractor. Bounded wait,
exclusive orchestration lock, immutable training inputs, and per-stage logs.
"""
import argparse,csv,json,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from extract_pose_cache import candidate_queue,extractor_spec,CACHE
from ai_fitness_coach.data.pose_cache import cache_key,cache_lock


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--training-python',type=Path,required=True)
    parser.add_argument('--max-wait-s',type=float,default=1200);parser.add_argument('--poll-s',type=float,default=30)
    args=parser.parse_args()
    if not args.training_python.is_file() or not 0<args.max_wait_s<=7200 or not 1<=args.poll_s<=60:
        raise ValueError('Existing training Python and bounded positive wait/poll required')
    out=ROOT/'results/seven_pipeline';out.mkdir(parents=True,exist_ok=True)
    with cache_lock(out):
        spec=extractor_spec(ROOT/'models/pose_landmarker_full.task')
        with (ROOT/'results/g6_group_review/source_local_proposals.csv').open(encoding='utf-8',newline='') as f:
            required={r['local_path'] for r in csv.DictReader(f) if r['source_id']=='seven' and r['proposed_partition']!='test'}
        queue=[r for r in candidate_queue('seven') if r['local_path'] in required]
        if len(queue)!=len(required):raise ValueError('Source proposal/candidate coverage mismatch')
        started=time.monotonic()
        while True:
            missing=sum(not (CACHE/(cache_key(r['sha256'],spec)+'.npz')).exists() for r in queue)
            print('Seven required pose files remaining:',missing,flush=True)
            if not missing:break
            if (ROOT/'results/g6_pose_extraction/STOP').exists():raise RuntimeError('Explicit extraction STOP remains respected')
            try:
                with cache_lock(CACHE):active=False
            except RuntimeError:active=True
            if not active:raise RuntimeError('Raw writer stopped before required source caches completed; no second writer started')
            if time.monotonic()-started>=args.max_wait_s:raise TimeoutError('Bounded source-cache wait expired; completed work is preserved')
            time.sleep(min(args.poll_s,args.max_wait_s-(time.monotonic()-started)))
        stages=[('features',sys.executable,['scripts/prepare_rgb_features.py']),
            ('prepare',sys.executable,['scripts/prepare_bag_training.py','--protocol','seven_bag_pilot']),
            ('train',str(args.training_python),['scripts/train_temporal_bags.py','--index','results/temporal_bag_preparation/seven_bag_pilot/latest.json']),
            ('verify',str(args.training_python),['scripts/verify_temporal_bags.py','--summary','results/temporal_bag_training/seven_bag_pilot/latest.json']),
            ('plot',str(args.training_python),['scripts/plot_temporal_bags.py','--summary','results/temporal_bag_training/seven_bag_pilot/latest.json']),
            ('errors',str(args.training_python),['scripts/analyze_source_errors.py','--summary','results/temporal_bag_training/seven_bag_pilot/latest.json']),
            ('readiness',sys.executable,['scripts/report_training_readiness.py'])]
        completed=[]
        for name,python,arguments in stages:
            print('STAGE',name,flush=True)
            with (out/(name+'.log')).open('w',encoding='utf-8') as log:
                result=subprocess.run([python,'-X','utf8',*arguments],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f'Stage {name} failed, see results/seven_pipeline/{name}.log')
            completed.append(name)
            (out/'status.json').write_text(json.dumps(dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),completed_stages=completed,
                status='completed_source_seven_not_full13' if name=='readiness' else 'running_source_pipeline',
                runtime_activation_allowed=False,final_test_evaluated=False),indent=2))
        print('COMPLETE seven-source training, validation replay and figures; full13/live acceptance remains pending',flush=True)


if __name__=='__main__':run()
