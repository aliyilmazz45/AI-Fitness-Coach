"""Read frozen checkpoints in the Torch environment; no fit and no test access."""
import argparse,json,sys
from pathlib import Path
from datetime import datetime,timezone
from uuid import uuid4
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.inference.source_video import source_video_analysis


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--video',type=Path,required=True);p.add_argument('--exercise');p.add_argument('--output',type=Path)
    args=p.parse_args();result=source_video_analysis(ROOT,args.video,exercise_id=args.exercise)
    output=args.output or ROOT/'results/source_video'/('run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid4().hex[:8]+'.json')
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_suffix('.partial')
    temporary.write_text(json.dumps(result,indent=2),encoding='utf-8');temporary.replace(output)
    print(json.dumps(dict(result_path=str(output),reference_units=result['reference_units'],form_status=result['form_status'])))
