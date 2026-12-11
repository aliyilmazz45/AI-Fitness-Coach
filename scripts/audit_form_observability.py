"""TRAIN-only Pose33 mask audit; no form fit, label transfer or acceptance."""
import argparse
from collections import defaultdict,Counter
from datetime import datetime,timezone
import hashlib,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.features.quality import JOINT_INDEX


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def audit(index_path):
    path=ROOT/index_path;data=json.loads(path.read_text(encoding='utf-8'))
    records=data['recordings']
    # Reject the whole input before opening even one array if any role is wrong.
    if not records or any(r['partition']!='train' for r in records):
        raise ValueError('Observability audit accepts original TRAIN recordings only')
    if any(r.get('source_domain')!='current_rgb_full_world' for r in records):
        raise ValueError('Only current Full RGB world features have this contract')
    catalog={e['id']:e for e in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
    if {r['exercise_id'] for r in records} != set(catalog):
        raise ValueError('Input must cover all 13 mandatory exercises')
    if len({r['feature_path'] for r in records})!=len(records):
        raise ValueError('Duplicate recording would change the frame denominator')
    groups=defaultdict(lambda:dict(recordings=0,frames=0,normalized_frames=0,any_framing_chain_world_frames=0,
        full_critical_world_frames=0,missing_joint_frames=Counter()))
    provenance=[]
    for r in records:
        f=ROOT/r['feature_path']
        if sha(f)!=r['feature_sha256']:raise ValueError('Feature checksum mismatch: '+str(f))
        x=np.load(f,mmap_mode='r',allow_pickle=False)
        if x.shape!=(r['frames'],314) or not np.isfinite(x).all():raise ValueError('Invalid feature schema/timeline')
        masks=x[:,132:165];norm=x[:,313]
        if not np.isin(masks,[0,1]).all() or not np.isin(norm,[0,1]).all():raise ValueError('Nonbinary feature masks')
        valid=masks.astype(bool)&norm[:,None].astype(bool)
        p=catalog[r['exercise_id']]
        chain=np.logical_or.reduce([valid[:,[JOINT_INDEX[n] for n in names]].all(axis=1) for names in p['framing_joint_sets'].values()])
        names=p['critical_measurement_joints'];critical=valid[:,[JOINT_INDEX[n] for n in names]].all(axis=1)
        for key in [(r['exercise_id'],'all_sources'),(r['exercise_id'],r['source_id'])]:
            row=groups[key];row['recordings']+=1;row['frames']+=len(x)
            row['normalized_frames']+=int(norm.sum());row['any_framing_chain_world_frames']+=int(chain.sum())
            row['full_critical_world_frames']+=int(critical.sum())
            row['missing_joint_frames'].update({n:int((~valid[:,JOINT_INDEX[n]]).sum()) for n in names})
        provenance.append(dict(feature_path=r['feature_path'],feature_sha256=r['feature_sha256'],frames=len(x)))
    rows=[]
    for (exercise,source),row in sorted(groups.items()):
        row['missing_joint_frames']=dict(row['missing_joint_frames'])
        row['world_chain_fraction']=row['any_framing_chain_world_frames']/row['frames'] if row['frames'] else None
        rows.append(dict(exercise_id=exercise,source_id=source,**row))
    result=dict(schema='form_world_observability_audit_v1',checked_at_utc=datetime.now(timezone.utc).isoformat(),
        original_TRAIN_only=True,test_arrays_opened=False,model_fit_performed=False,
        runtime_activation_allowed=False,world_masks_only_not_image_framing=True,
        denominator='Unique recording feature samples at 20Hz; not repetitions or independent people',
        missing_joint_counts_overlap=True,index_path=index_path,index_sha256=sha(path),
        recordings=len(records),feature_frames=sum(r['frames'] for r in provenance),rows=rows,
        provenance=provenance)
    out=ROOT/'results/form_feedback';out.mkdir(parents=True,exist_ok=True)
    (out/'observability.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=['# Form gözlenebilirliği — TRAIN maskeleri','',
        'Bu rapor yalnız world özellik maskelerini inceler; doğru/hatalı form, anatomik doğruluk, kamera açısı veya canlı kabul sonucu değildir.',
        'Her kayıt bir kez sayılır. Örnekler 20 Hz özellik zaman adımlarıdır; tekrar veya bağımsız kişi sayısı değildir. Görünürlük eşikleri değiştirilmedi.',
        '', '| Hareket | Kayıt | Özellik örneği | World zinciri ölçülebilir |', '| --- | ---: | ---: | ---: |']
    for r in rows:
        if r['source_id']=='all_sources':report.append(f"| {r['exercise_id']} | {r['recordings']} | {r['frames']} | %{100*r['world_chain_fraction']:.2f} |")
    report+=['','Zincirin görünmesi doğru form anlamına gelmez. Detaylı hata türleri için ayrı eklem, görüş, zaman ve etiket kanıtı gerekir.',
        'Kaynak bazlı ayrım, örtüşen eklem kayıpları ve SHA-256 envanteri: `results/form_feedback/observability.json`. Kapalı test ve validation koordinatları açılmadı.']
    (ROOT/'docs/FORM_OBSERVABILITY.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['recordings','feature_frames','test_arrays_opened','model_fit_performed']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--index',default='results/form_duration_trial/20261210T205307_6747eb72/train_index.json')
    audit(parser.parse_args().index)
