"""Export curves, unknown-inclusive confusion matrices and class CSVs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path):
    summary=json.loads(path.read_text());out=path.parent
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for arch in summary['results']:
        history=json.loads((out/(arch+'_history.json')).read_text());epochs=[h['epoch'] for h in history]
        axes[0].plot(epochs,[h['train_loss'] for h in history],label=arch)
        axes[1].plot(epochs,[h['validation']['recognition']['accuracy'] for h in history],label=arch)
        axes[2].plot(epochs,[h['validation']['manual_form']['accuracy'] for h in history],label=arch)
    for ax,title in zip(axes,['Train bag loss','Validation exercise accuracy','Validation manual-form accuracy']):
        ax.set_title(title);ax.set_xlabel('Epoch');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('REHAB24 conditional core views — all 466 validation references')
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.8));rows=[]
    for ax,(arch,res) in zip(axes,summary['results'].items()):
        metrics=res['validation']['manual_form'];cm=np.array(metrics['confusion_matrix']);labels=metrics['confusion_labels']
        ax.imshow(cm[:2,:],cmap='Blues');ax.set_xticks(range(len(labels)),[{0:'Correct',1:'Incorrect',2:'Unknown'}[v] for v in labels])
        ax.set_yticks([0,1],['Correct','Incorrect']);ax.set_xlabel('Predicted');ax.set_ylabel('Source label');ax.set_title(arch.upper())
        for y in range(2):
            for x in range(len(labels)):ax.text(x,y,str(cm[y,x]),ha='center',va='center')
        for key,cell in res['breakdown'].items():
            rows.append(dict(architecture=arch,group=key,references=cell['references'],covered=cell['covered'],
                             recognition_accuracy=cell['recognition_accuracy'],form_accuracy=cell['manual_form']['accuracy'],
                             form_macro_f1=cell['manual_form']['macro_f1'],false_correct=cell['false_correct'],
                             incorrect_references=cell['incorrect_references']))
    fig.suptitle('Manual form — missing evidence stays unknown')
    fig.tight_layout();fig.savefig(out/'form_confusion.png',dpi=170);plt.close(fig)
    with (out/'subgroup_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Exported learning_curves.png, form_confusion.png and subgroup_metrics.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);args=parser.parse_args();plot(args.summary)
