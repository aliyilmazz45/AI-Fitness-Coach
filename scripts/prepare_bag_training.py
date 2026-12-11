"""Build strict source-unit training indices; do not guess global identities."""
import argparse,csv,json,sys,uuid
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.data.bags import from_repetition_index,quality_windows,validate_bag_index
from ai_fitness_coach.data.training import validate_training_index,CATALOG_IDS
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.world import load_config


def read_csv(name):
    with (ROOT/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def immutable_input(path):
    """A catch-up update to latest.json must not invalidate an existing experiment."""
    digest=sha256(path);out=ROOT/'results/temporal_bag_preparation/inputs';out.mkdir(parents=True,exist_ok=True)
    target=out/(digest+'.json')
    if not target.exists():
        temp=target.with_suffix('.partial');temp.write_bytes(path.read_bytes());temp.replace(target)
    if sha256(target)!=digest:raise ValueError('Input snapshot checksum mismatch')
    return target.relative_to(ROOT).as_posix(),digest


def build(protocol):
    config=json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8'))
    config.update(batch_size=32,max_train_windows_per_bag=8,evaluation_chunk_windows=128,
        supervision_unit='source_video_or_repetition_view',pooling='mean_window_latent')
    provenance={p:sha256(ROOT/p) for p in ['scripts/prepare_bag_training.py','configs/training.json',
        'src/ai_fitness_coach/data/bags.py','results/g6_group_review/source_local_proposals.csv']}
    if protocol=='rehab26_bag_pilot':
        path=ROOT/'results/temporal_preparation/latest.json';base=json.loads(path.read_text(encoding='utf-8'))
        validate_training_index(base,'rehab26_pilot')
        # Preserve frozen source index and its original dependencies.
        for p,digest in base['provenance_sha256'].items():
            if sha256(ROOT/p)!=digest:raise ValueError('Source preparation dependency changed: '+p)
        provenance.update(base['provenance_sha256']);snapshot,digest=immutable_input(path);provenance[snapshot]=digest
        recordings=base['recordings'];bags=from_repetition_index(base)
        supported=base['supported_exercise_ids'];domain=base['source_domain'];roles=base['subject_roles']
    elif protocol in {'seven_bag_pilot','rehab24_recognition_pilot'}:
        source_id='seven' if protocol=='seven_bag_pilot' else 'rehab24'
        path=ROOT/'results/temporal_rgb_features/latest.json';features=json.loads(path.read_text())
        snapshot,digest=immutable_input(path);provenance[snapshot]=digest
        proposals={r['local_path']:r for r in read_csv('results/g6_group_review/source_local_proposals.csv') if r['source_id']==source_id}
        manifest='results/g4_data_audit/seven_candidates.csv' if source_id=='seven' else 'results/g4_data_audit/video_manifest.csv'
        sources=[r for r in read_csv(manifest) if r['source_id']==source_id]
        provenance[manifest]=sha256(ROOT/manifest)
        available={r['source_path']:r for r in features['records'] if r['source_id']==source_id}
        selected=[r for r in sources if proposals[r['local_path']]['proposed_partition']!='test']
        missing=[r['local_path'] for r in selected if r['local_path'] not in available]
        if missing:raise ValueError(f'{source_id} source training waits for {len(missing)} train/validation feature caches; no partial-class substitution')
        recordings=[];bags=[];roles={}
        for source in selected:
            f=available[source['local_path']];p=proposals[source['local_path']]
            if sha256(ROOT/f['feature_path'])!=f['feature_sha256']:raise ValueError('Feature hash mismatch')
            x=np.load(ROOT/f['feature_path'],mmap_mode='r',allow_pickle=False)
            common=dict(source_id=source_id,source_path=source['local_path'],source_sha256=source['sha256'],
                feature_path=f['feature_path'],feature_sha256=f['feature_sha256'],subject_id=p['group_id'],
                capture_group_id=p['recording_group_id'],partition=p['proposed_partition'],exercise_id=source['exercise_id'],
                class_index=CATALOG_IDS.index(source['exercise_id']))
            recordings.append(dict(common,frames=len(x)))
            bags.append(dict(common,bag_id='video:'+source['sha256'],annotation_unit='video',
                form_target={'correct':0,'incorrect':1}.get(source['form_label'],-1) if source_id=='seven' else -1,
                windows=quality_windows(x,config)))
            roles[p['group_id']]=p['proposed_partition']
        supported=list(CATALOG_IDS[:7]) if source_id=='seven' else ['E01','E08','E09','E10','E11','E12']
        domain='current_rgb_full_world'
    else:raise ValueError('Unknown source pilot; full13 needs a verified identity and interval protocol')
    result=dict(schema='temporal_bag_index_v1',protocol=protocol,status='source_local_research_not_full13',
        class_schema_version=3,catalog_ids=list(CATALOG_IDS),supported_exercise_ids=supported,
        settings=config,feature_config=load_config(),source_domain=domain,subject_roles=roles,
        recordings=recordings,bags=bags,provenance_sha256=provenance,
        runtime_activation_allowed=False,final_split_approved=False,opened_test_arrays=0,
        limits=['Source-local experiment; all 13 movements remain mandatory',
                'Video or repetition-view is the supervision unit; no per-frame form truth',
                'Synchronized cameras remain correlated; source-ID grouping is not global identity proof',
                'No live/unknown/rest validation or runtime activation'])
    validate_bag_index(result)
    return result


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',choices=['rehab26_bag_pilot','seven_bag_pilot','rehab24_recognition_pilot'],default='rehab26_bag_pilot');args=parser.parse_args()
    index=build(args.protocol);out=ROOT/'results/temporal_bag_preparation'/args.protocol;(out/'runs').mkdir(parents=True,exist_ok=True)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    text=json.dumps(index,indent=2)
    with (out/'runs'/(run_id+'.json')).open('x') as f:f.write(text)
    temp=out/'latest.partial';temp.write_text(text);temp.replace(out/'latest.json')
    print(json.dumps(dict(protocol=args.protocol,recordings=len(index['recordings']),bags=len(index['bags']),
        nonempty_bags=sum(bool(b['windows']) for b in index['bags']),counts=dict(Counter(b['partition']+':'+b['exercise_id'] for b in index['bags'])))))


if __name__=='__main__':run()
