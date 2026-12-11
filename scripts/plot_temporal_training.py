"""Export measured learning curves, confusion matrices and epoch metrics."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def run():
    summary=json.loads((ROOT/'results/temporal_training/latest.json').read_text())
    directory=ROOT/'results/temporal_training'/summary['run_id'];figures=directory/'figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True);rows=[]
    for architecture in summary['results']:
        history=json.loads((directory/(architecture+'_history.json')).read_text())
        epochs=[r['epoch'] for r in history]
        axes[0].plot(epochs,[r['train_loss'] for r in history],marker='.',label=architecture.upper())
        axes[1].plot(epochs,[r['validation']['all_reference_views']['recognition']['macro_f1'] for r in history],marker='.',label=architecture.upper())
        axes[2].plot(epochs,[r['validation']['all_reference_views']['manual_form']['macro_f1'] for r in history],marker='.',label=architecture.upper())
        for r in history:
            primary=r['validation']['all_reference_views']
            rows.append(dict(architecture=architecture,epoch=r['epoch'],train_loss=r['train_loss'],
                validation_rep_view_recognition_macro_f1=primary['recognition']['macro_f1'],
                validation_rep_view_manual_form_macro_f1=primary['manual_form']['macro_f1'],
                selection_score=r['selection_score'],elapsed_s=r['elapsed_s']))
    for ax,title in zip(axes,['Training loss','Validation movement Macro-F1','Validation manual form Macro-F1']):
        ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend()
    axes[1].set_ylim(0,1.02);axes[2].set_ylim(0,1.02)
    exercised=' / '.join(summary['trained_exercise_ids'])
    participants=sum(p=='validation' for p in summary['subject_roles'].values())
    fig.suptitle(f"{summary['protocol']}: {exercised}, {participants} validation participant(s), test unopened")
    fig.savefig(figures/'learning_curves.png',dpi=180);plt.close(fig)
    with (directory/'metrics.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    selected=summary['results'][summary['selected_architecture']]['validation']['all_reference_views']
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,metrics,title,names in [
        (axes[0],selected['recognition'],'Movement',['E01','E10','E13']),
        (axes[1],selected['manual_form'],'Form (known manual exercise)',['Correct','Incorrect'])]:
        matrix=np.array(metrics['confusion_matrix']);labels=metrics['confusion_labels']
        display=[f'E{i+1:02d}' if i<13 else 'Unknown' for i in labels] if title=='Movement' else ['Correct' if i==0 else 'Incorrect' if i==1 else 'Unknown' for i in labels]
        ax.imshow(matrix,cmap='Blues');ax.set_xticks(range(len(labels)),display,rotation=25,ha='right')
        ax.set_yticks(range(len(labels)),display);ax.set_xlabel('Predicted');ax.set_ylabel('Reference');ax.set_title(title)
        for i in range(len(labels)):
            for j in range(len(labels)):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    fig.suptitle(summary['selected_architecture'].upper()+f" source validation: {selected['reference_views']} correlated repetition-views, test unopened")
    fig.savefig(figures/'confusion_matrices.png',dpi=180);plt.close(fig)
    print(str(figures))


if __name__=='__main__':run()
