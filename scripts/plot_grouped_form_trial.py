"""Export internal OOF form comparisons with explicit reference counts."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path):
    s=json.loads(path.read_text());out=path.parent;fig,axes=plt.subplots(1,2,figsize=(12,4));groups=s['train_groups'];pos=np.arange(len(groups))
    csv_rows=[]
    for variant,offset in [('raw_form_cnn',-.18),('invariant_form_cnn',.18)]:
        result=s['results'][variant];label='Raw form CNN' if variant=='raw_form_cnn' else 'Invariant form CNN'
        values=[f['metrics']['form']['macro_f1'] for f in result['folds']]
        axes[0].bar(pos+offset,values,width=.36,label=label)
        exercises=list(result['per_exercise']);axes[1].bar(np.arange(len(exercises))+offset,[result['per_exercise'][e]['form']['macro_f1'] for e in exercises],width=.36,label=label)
        for fold in result['folds']:
            m=fold['metrics'];csv_rows.append(dict(variant=variant,heldout_subject=fold['heldout_subject'],references=m['reference_views'],unknown=m['unknown'],accuracy=m['form']['accuracy'],macro_f1=m['form']['macro_f1'],false_correct=m['false_correct'],incorrect_references=m['incorrect_references']))
    counts=[f['metrics']['reference_views'] for f in s['results']['raw_form_cnn']['folds']]
    axes[0].set_xticks(pos,[g.split(':')[1]+'\nn='+str(n) for g,n in zip(groups,counts)]);axes[0].set_title('Held-out TRAIN source person');axes[1].set_xticks(np.arange(len(exercises)),exercises);axes[1].set_title('Pooled OOF by exercise')
    for ax in axes:ax.set_ylim(0,1);ax.set_ylabel('Form Macro F1');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Internal TRAIN-only comparison — no external validation/test')
    fig.tight_layout();fig.savefig(out/'oof_comparison.png',dpi=170);plt.close(fig)
    with (out/'fold_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    print('Saved oof_comparison.png and fold_metrics.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);args=parser.parse_args();plot(args.summary)
