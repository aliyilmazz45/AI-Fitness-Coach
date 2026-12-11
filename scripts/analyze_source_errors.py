"""All-reference validation errors and confidence/coverage, never final-test tuning."""
import argparse,csv,json,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from train_temporal_bags import Bags,collate,load_arrays
from train_temporal import classification_metrics


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--summary',type=Path,required=True);args=parser.parse_args()
    summary=json.loads(args.summary.read_text());index_path=ROOT/summary['index_path']
    if sha256(index_path)!=summary['index_sha256']:raise ValueError('Index changed')
    index=json.loads(index_path.read_text());torch.set_num_threads(index['settings']['cpu_threads'])
    _,arrays=load_arrays(index)
    result=summary['results'][summary['selected_architecture']]
    checkpoint=TemporalBagCheckpoint(ROOT/result['checkpoint'],allow_incomplete_research=True)
    references=[b for b in index['bags'] if b['partition']=='validation']
    loader=DataLoader(Bags(references,arrays,index['settings']),batch_size=index['settings']['batch_size'],collate_fn=collate)
    predictions={}
    with torch.inference_mode():
        for x,owners,y,f,ids in loader:
            logits,manual=checkpoint.model.forward_bags(x,owners,len(y),y,chunk_size=128)
            p=logits.softmax(1).numpy();q=manual.softmax(1).numpy()
            for i,key in enumerate(ids):predictions[key]=(p[i],q[i])
    rows=[]
    for b in references:
        values=predictions.get(b['bag_id']);p,q=values if values else (None,None)
        rows.append(dict(bag_id=b['bag_id'],source_path=b['source_path'],subject_group=b['subject_id'],
            exercise_id=b['exercise_id'],annotation_unit=b['annotation_unit'],reference_class=b['class_index'],
            predicted_class=int(p.argmax()) if p is not None else 13,
            reference_form=b['form_target'],predicted_manual_form=int(q.argmax()) if q is not None and b['form_target']>=0 else 2,
            form_confidence=float(q.max()) if q is not None and b['form_target']>=0 else None,
            usable_windows=len(b['windows'])))
    labels=[index['catalog_ids'].index(e) for e in index['supported_exercise_ids']]
    recognition=classification_metrics([r['reference_class'] for r in rows],[r['predicted_class'] for r in rows],labels)
    known=[r for r in rows if r['reference_form']>=0]
    manual=classification_metrics([r['reference_form'] for r in known],[r['predicted_manual_form'] for r in known],[0,1]) if known else None
    if recognition!=result['validation']['recognition'] or manual!=result['validation']['manual_form']:
        raise ValueError('Detailed analysis does not reproduce frozen validation metrics')
    by_exercise={}
    for e in index['supported_exercise_ids']:
        selected=[r for r in rows if r['exercise_id']==e];forms=[r for r in selected if r['reference_form']>=0]
        by_exercise[e]=dict(reference_bags=len(selected),covered_bags=sum(r['usable_windows']>0 for r in selected),
            recognition_accuracy=sum(r['reference_class']==r['predicted_class'] for r in selected)/len(selected),
            form=classification_metrics([r['reference_form'] for r in forms],[r['predicted_manual_form'] for r in forms],[0,1]) if forms else None)
    confidence=[]
    for threshold in [.5,.6,.7,.8,.9,.95]:
        if not known:break
        decided=[r for r in known if r['form_confidence'] is not None and r['form_confidence']>=threshold]
        correct=sum(r['reference_form']==r['predicted_manual_form'] for r in decided)
        approved=[r for r in decided if r['predicted_manual_form']==0]
        confidence.append(dict(threshold=threshold,decisions=len(decided),coverage=len(decided)/len(known),
            classified_accuracy=correct/len(decided) if decided else None,all_reference_correct_fraction=correct/len(known),
            predicted_correct_precision=sum(r['reference_form']==0 for r in approved)/len(approved) if approved else None))
    groups={}
    for g in sorted({r['subject_group'] for r in rows}):
        selected=[r for r in rows if r['subject_group']==g]
        groups[g]=dict(reference_bags=len(selected),recognition_correct=sum(r['reference_class']==r['predicted_class'] for r in selected),
            labeled_form_bags=sum(r['reference_form']>=0 for r in selected),
            manual_form_correct=sum(r['reference_form']>=0 and r['reference_form']==r['predicted_manual_form'] for r in selected))
    report=dict(run_id=summary['run_id'],protocol=index['protocol'],architecture=summary['selected_architecture'],
        validation_reproduced=True,reference_bags=len(rows),validation_subject_groups=len(groups),
        annotation_units=dict(Counter(r['annotation_unit'] for r in rows)),by_exercise=by_exercise,by_subject_group=groups,
        form_confidence_curve=confidence,new_runtime_threshold_selected=False,final_test_evaluated=False,
        index_sha256=summary['index_sha256'],checkpoint_sha256=result['checkpoint_sha256'],analysis_script_sha256=sha256(Path(__file__)),
        limits=['Source-local development validation only; camera views and recordings within a person are correlated',
                'Video-unit form is not per-frame or repetition ground truth; no unseen error localization',
                'Selective accuracy must be reported with coverage and all-reference correct fraction'])
    out=ROOT/'results/temporal_bag_training'/summary['run_id'];(out/'error_analysis.json').write_text(json.dumps(report,indent=2))
    with (out/'validation_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(report))


if __name__=='__main__':run()
