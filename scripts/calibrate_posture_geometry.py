"""Source-local geometry pilot on pre-grouped train/validation images only.

Does not approve person-independent evaluation or train an exercise model.
"""
from collections import Counter
from datetime import datetime,timezone
import csv,json,sys,uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import cv2
import mediapipe as mp
import numpy as np
from ai_fitness_coach.analysis.posture import LABELS,PostureClassifier,posture_geometry
from ai_fitness_coach.data.pose_cache import sha256

SOURCE_LABELS={'goodposture':'suitable','forwardbadposture':'forward_lean','backwardbadposture':'backward_lean'}


def metrics(rows,classifier):
    cm=np.zeros((3,4),dtype=int);valid=0
    for row in rows:
        geometry=row['geometry'];valid+=geometry.valid
        predicted,_=classifier.predict(geometry)
        cm[LABELS.index(row['label']),LABELS.index(predicted) if predicted in LABELS else 3]+=1
    stats={}
    for i,label in enumerate(LABELS):
        tp=int(cm[i,i]);p=tp/max(1,int(cm[:,i].sum()));r=tp/max(1,int(cm[i,:].sum()))
        stats[label]=dict(precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0,support=int(cm[i,:].sum()))
    n=int(cm.sum());classified=int(cm[:,:3].sum());correct=int(np.trace(cm[:,:3]))
    return dict(samples=n,observable=valid,geometry_coverage=valid/max(n,1),classified=classified,
                classified_coverage=classified/max(n,1),accuracy_all=correct/max(n,1),
                accuracy_classified=correct/max(classified,1),macro_f1_all=float(np.mean([s['f1'] for s in stats.values()])),
                by_class=stats,confusion_matrix=cm.tolist(),prediction_columns=list(LABELS)+['unknown'])


def run():
    def read(path):return list(csv.DictReader((ROOT/path).open(encoding='utf-8',newline='')))
    proposals=read('results/g6_group_review/source_local_proposals.csv')
    manifest={r['local_path']:r for r in read('results/g4_data_audit/sitting_fingerprint_manifest.csv')}
    source=[r for r in proposals if r['source_id']=='sitting']
    groups={}
    for row in source:groups.setdefault(row['group_id'],set()).add(row['proposed_partition'])
    if any(len(v)>1 for v in groups.values()):raise ValueError('Posture duplicate group crosses folds')
    selected=[r for r in source if r['proposed_partition'] in {'train','validation'}]
    # The test images are not decoded or passed to MediaPipe.
    model_path=ROOT/'models/pose_landmarker_full.task';model_hash=sha256(model_path)
    spec=dict(schema='posture_image_pose_v1',model_sha256=model_hash,mediapipe_version=mp.__version__,
              mode='IMAGE',num_poses=1,code_sha256=sha256(Path(__file__)))
    cache=ROOT/'data/interim/posture_pose_cache';cache.mkdir(parents=True,exist_ok=True)
    detector=mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_poses=1,output_segmentation_masks=False))
    loaded={'train':[],'validation':[]};reuse=0;extracted=0
    try:
        for i,row in enumerate(selected):
            record=manifest[row['local_path']]
            if record['single_label_candidate']!='True' or row['class_id']!=record['source_label']:
                raise ValueError('Unapproved or conflicting source label')
            source_hash=sha256(ROOT/row['local_path'])
            if source_hash!=record['sha256']:raise ValueError('Source image changed')
            import hashlib
            key=hashlib.sha256(json.dumps(dict(source_sha256=source_hash,**spec),sort_keys=True).encode()).hexdigest()
            target=cache/(key+'.npz')
            if target.exists():
                with np.load(target,allow_pickle=False) as data:
                    points=data['points'];detected=bool(data['detected']);size=data['size']
                    if points.shape!=(33,4) or not np.isfinite(points).all() or size.shape!=(2,):
                        raise ValueError('Invalid posture cache')
                reuse+=1
            else:
                bgr=cv2.imread(str(ROOT/row['local_path']))
                if bgr is None:raise ValueError('Image decode failed')
                h,w=bgr.shape[:2];size=np.array([w,h])
                result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))))
                detected=bool(result.pose_landmarks)
                points=np.array([[p.x,p.y,p.z,p.visibility] for p in result.pose_landmarks[0]],np.float32) if detected else np.zeros((33,4),np.float32)
                with target.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,points=points,detected=detected,size=size)
                target.with_suffix('.partial').replace(target);extracted+=1
            geometry=posture_geometry(points if detected else None,size)
            loaded[row['proposed_partition']].append(dict(geometry=geometry,label=SOURCE_LABELS[row['class_id']],
                source_path=row['local_path'],group_id=row['group_id'],sha256=source_hash))
            if (i+1)%100==0:print('POSE',i+1,'/',len(selected),flush=True)
    finally:detector.close()
    train=[r for r in loaded['train'] if r['geometry'].valid]
    counts=Counter(r['label'] for r in train)
    if any(counts[label]<5 for label in LABELS):raise ValueError('Insufficient observable train samples per posture class')
    x=np.stack([r['geometry'].vector for r in train])
    scale=np.maximum(np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0),5.)
    centroids=[];radii=[]
    for label in LABELS:
        part=np.stack([r['geometry'].vector for r in train if r['label']==label]);center=np.median(part,axis=0)
        centroids.append(center.tolist());radii.append(max(.1,float(np.quantile(np.linalg.norm((part-center)/scale,axis=1),.95))))
    artifact=dict(schema='posture_geometry_centroids_v1',labels=list(LABELS),centroids=centroids,scale=scale.tolist(),
        radii=radii,minimum_margin=.10,visibility_threshold=.7,source='sitting',
        status='source_local_geometry_calibration_not_person_independent',person_independence_verified=False,
        feature_schema='aspect_corrected_side_torso_head_v1',source_validation_passed=False)
    classifier=PostureClassifier(artifact);val=metrics(loaded['validation'],classifier)
    gate=(val['macro_f1_all']>=.5 and val['classified_coverage']>=.25
          and val['by_class']['suitable']['precision']>=.8
          and all(s['support']>=5 for s in val['by_class'].values()))
    artifact.update(source_validation_passed=gate,validation=val,
        gate=dict(minimum_macro_f1_all=.5,minimum_classified_coverage=.25,minimum_suitable_precision=.8),
        provenance_sha256={p:sha256(ROOT/p) for p in ['scripts/calibrate_posture_geometry.py',
            'src/ai_fitness_coach/analysis/posture.py','results/g6_group_review/source_local_proposals.csv',
            'results/g4_data_audit/sitting_fingerprint_manifest.csv']},pose_spec=spec)
    out=ROOT/'results/posture_geometry';(out/'runs').mkdir(parents=True,exist_ok=True)
    report=dict(artifact=artifact,train=metrics(loaded['train'],classifier),validation=val,
        observable_train_counts=dict(counts),pose_extracted=extracted,pose_reused=reuse,
        opened_test_images=0,model_is_deep_learning=False,pretrained_pose_is_deep_learning=True,
        final_split_approved=False,live_geometry_enabled=gate,
        limits=['Source group split preserves known image/augmentation/near-duplicate connections, not verified person/session identity',
                'No test image decoding; all unknown predictions remain errors in full-denominator metrics',
                'Image inference mode differs from temporal live pose; camera domain acceptance remains open',
                'Not a sitting-vs-standing detector; user explicitly selects sitting mode',
                'Ear anatomy and camera view remain limitations; no medical accuracy claim'],
        records=[dict(source_path=r['source_path'],sha256=r['sha256'],group_id=r['group_id'],partition=part,
                      label=r['label'],geometry=r['geometry'].__dict__) for part,rows in loaded.items() for r in rows])
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    data=json.dumps(report,indent=2)
    with (out/'runs'/(run_id+'.json')).open('x',encoding='utf-8') as f:f.write(data)
    (out/'latest.json').write_text(data,encoding='utf-8')
    (ROOT/'models/posture_geometry.json').write_text(json.dumps(artifact,indent=2),encoding='utf-8')
    print('VALIDATION',json.dumps(val),'GATE',gate,flush=True)


if __name__=='__main__':run()
