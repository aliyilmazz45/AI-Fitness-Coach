"""Export real source-unit training histories and all-reference matrices."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--summary',type=Path,default=ROOT/'results/temporal_bag_training/latest.json');args=parser.parse_args()
    report=json.loads(args.summary.read_text());out=ROOT/'results/temporal_bag_training'/report['run_id']
    figures=out/'figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4));rows=[]
    for arch in report['results']:
        history=json.loads((out/(arch+'_history.json')).read_text())
        for h in history:
            rows.append(dict(architecture=arch,epoch=h['epoch'],train_loss=h['train_loss'],
                recognition_f1=h['validation']['recognition']['macro_f1'],manual_form_f1=h['validation']['manual_form']['macro_f1'] if h['validation']['manual_form'] else None))
        axes[0].plot([h['epoch'] for h in history],[h['train_loss'] for h in history],label=arch)
        axes[1].plot([h['epoch'] for h in history],[h['validation']['recognition']['macro_f1'] for h in history],label=arch+' movement')
        if history[0]['validation']['manual_form']:
            axes[1].plot([h['epoch'] for h in history],[h['validation']['manual_form']['macro_f1'] for h in history],label=arch+' form',linestyle='--')
    axes[0].set_title('One loss per source unit');axes[1].set_title('Validation Macro-F1')
    for ax in axes:ax.set_xlabel('Epoch');ax.legend();ax.grid(alpha=.2)
    fig.suptitle(report['protocol']+'; development validation, test unopened');fig.tight_layout();fig.savefig(figures/'learning_curves.png',dpi=160);plt.close(fig)
    best=report['selected_architecture'];metrics=report['results'][best]['validation']
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,title in zip(axes,['recognition','manual_form'],['Movement','Form (known exercise)']):
        data=metrics[key]
        if data is None:
            ax.axis('off');ax.text(.5,.5,'Form untrained: interval convention unresolved',ha='center',va='center',wrap=True);continue
        labels=[str(v) for v in data['confusion_labels']];matrix=data['confusion_matrix']
        ax.imshow(matrix,cmap='Blues');ax.set_xticks(range(len(labels)),labels);ax.set_yticks(range(len(labels)),labels)
        for y,row in enumerate(matrix):
            for x,value in enumerate(row):ax.text(x,y,str(value),ha='center',va='center',color='black',bbox=dict(facecolor='white',alpha=.7,edgecolor='none'))
        ax.set_xlabel('Predicted');ax.set_ylabel('Reference');ax.set_title(title)
    fig.suptitle(best.upper()+': '+str(metrics['reference_bags'])+' correlated source-unit views; test unopened')
    fig.tight_layout();fig.savefig(figures/'confusion_matrices.png',dpi=160);plt.close(fig)
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(str(figures))


if __name__=='__main__':run()
