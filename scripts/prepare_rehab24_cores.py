"""Audit conditional repetition interiors; preserve raw bounds and closed test."""
import csv,json,sys,uuid
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.repetition_core import common_core,causal_feature_support,core_windows,validate_core_index,HYPOTHESES
from ai_fitness_coach.data.bags import validate_bag_index


def read(path,delimiter=','):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=delimiter))


def build():
    config_path=ROOT/'configs/rehab24_core_protocol.json';config=json.loads(config_path.read_text())
    if tuple(config['hypotheses'])!=HYPOTHESES or not all(config[k] for k in ['require_all_hypotheses_in_bounds','use_intersection_only','require_velocity_predecessor_in_core']):
        raise ValueError('Unsupported frozen core policy')
    base_path=ROOT/config['parent_index'];base=json.loads(base_path.read_text());validate_bag_index(base)
    if base['protocol']!='rehab24_recognition_pilot' or base['source_domain']!='current_rgb_full_world':
        raise ValueError('Expected frozen REHAB24 RGB source index')
    settings=base['settings']
    if any(config[k]!=settings[k] for k in ['window_frames','stride_frames','target_hz']):
        raise ValueError('Do not tune temporal settings while inspecting repetition cores')
    paths=['configs/rehab24_core_protocol.json',config['parent_index'],
           'data/raw/rehab24/metadata/Segmentation.csv','data/raw/rehab24/metadata/Segmentation.txt',
           'results/g4_data_audit/repetition_view_manifest.csv','results/g6_group_review/source_local_proposals.csv',
           'scripts/prepare_rehab24_cores.py','src/ai_fitness_coach/data/repetition_core.py',
           'src/ai_fitness_coach/data/bags.py','src/ai_fitness_coach/features/world.py']
    provenance={p:sha256(ROOT/p) for p in paths}
    labels=read('data/raw/rehab24/metadata/Segmentation.csv',';')
    keyed={}
    for label in labels:
        key=(label['video_id'],int(label['first_frame']),int(label['last_frame']))
        if key in keyed:raise ValueError('Duplicate raw repetition key')
        keyed[key]=label
    refs=read('results/g4_data_audit/repetition_view_manifest.csv')
    by_source=defaultdict(list)
    for ref in refs:
        if ref['source_id']=='rehab24':by_source[ref['local_path']].append(ref)
    proposals={r['local_path']:r for r in read('results/g6_group_review/source_local_proposals.csv') if r['source_id']=='rehab24'}
    recordings=[];bags=[];counts=Counter();metadata_hashes={};pose_hashes={}
    # Scope/partition validation precedes all coordinate/timestamp opens.
    for rec in base['recordings']:
        if proposals[rec['source_path']]['proposed_partition']!=rec['partition'] or rec['partition']=='test':
            raise ValueError('Source split changed')
    for number,rec in enumerate(base['recordings'],1):
        path=ROOT/rec['feature_path'];meta_path=path.with_suffix('.json')
        meta=json.loads(meta_path.read_text());signature=meta['signature']
        if (meta['source_path']!=rec['source_path'] or meta['source_id']!='rehab24'
                or signature['source_sha256']!=rec['source_sha256']
                or meta['feature_sha256']!=rec['feature_sha256'] or sha256(path)!=rec['feature_sha256']):
            raise ValueError('Feature provenance changed')
        native_path=ROOT/'data/interim/rgb_pose_cache'/(signature['pose_cache_key']+'.npz')
        if sha256(native_path)!=signature['pose_cache_sha256']:raise ValueError('Pose provenance changed')
        with np.load(native_path,allow_pickle=False) as poses:times=poses['timestamps_s']
        if len(times)!=meta['native_frames'] or not np.allclose(times,np.arange(len(times))/30,atol=1e-8,rtol=0):
            raise ValueError('Expected complete 30 FPS native timeline starting at zero')
        grid,indices,usable=causal_feature_support(times,target_hz=settings['target_hz'],max_age_s=signature['settings']['max_resample_age_s'])
        x=np.load(path,mmap_mode='r',allow_pickle=False)
        if x.shape!=(len(grid),314) or len(grid)!=rec['frames'] or x.dtype!=np.float32:
            raise ValueError('Feature timeline does not match native support')
        metadata_hashes[meta_path.relative_to(ROOT).as_posix()]=sha256(meta_path)
        pose_hashes[native_path.relative_to(ROOT).as_posix()]=signature['pose_cache_sha256']
        recordings.append(dict(rec,native_frames=len(times),feature_metadata_path=meta_path.relative_to(ROOT).as_posix(),
                               native_pose_path=native_path.relative_to(ROOT).as_posix()))
        for ref in by_source[rec['source_path']]:
            record=ref['capture_group_id'].split(':',1)[1];first=int(ref['first_frame']);last=int(ref['last_frame'])
            raw=keyed[(record,first,last)]
            label={'1':'correct','0':'incorrect'}[raw['correctness']]
            if (label!=ref['form_label'] or 'rehab24:'+raw['person_id']!=ref['subject_id']
                    or ref['exercise_id']!=rec['exercise_id'] or int(ref['asset_frames'])!=len(times)):
                raise ValueError('Raw source label/asset mismatch')
            core=common_core(first,last,len(times));windows=core_windows(x,core,indices,usable,settings)
            for w in windows:
                support=indices[w['window_start']:w['window_stop']]
                w.update(support_native_min=int(support.min()),support_native_max=int(support.max()),
                         support_velocity_predecessor_min=int(support.min()-1))
            bag=dict(rec,bag_id=rec['source_path']+'::'+ref['physical_rep_id'],
                     physical_rep_id=ref['physical_rep_id'],source_first_frame=first,source_last_frame=last,
                     source_repetition_number=int(raw['repetition_number']),native_frames=len(times),
                     annotation_unit='repetition_core_view',source_form=label,form_target={'correct':0,'incorrect':1}[label],
                     core=core,windows=windows,source_camera_view=ref['camera_view'],
                     source_extra_person_flag=int(raw['extra_person_in_cam'+ref['camera_view'].replace('camera','')]),
                     source_subtype=raw['exercise_subtype'],source_mocap_erroneous=int(raw['mocap_erroneous']))
            bags.append(bag);counts[core['status']]+=1
        if number%20==0:print('REHAB24 core audit',number,'/',len(base['recordings']),flush=True)
    index=dict(schema='rehab24_core_index_v1',protocol='conditional_source_repetition_core_research',
               class_schema_version=3,catalog_ids=base['catalog_ids'],supported_exercise_ids=config['supported_exercise_ids'],
               settings=settings,feature_config=base['feature_config'],source_domain=base['source_domain'],
               subject_roles=base['subject_roles'],recordings=recordings,bags=bags,
               provenance_sha256=provenance,feature_metadata_sha256=metadata_hashes,native_pose_sha256=pose_hashes,
               runtime_activation_allowed=False,training_authorized_by_this_index=False,
               final_split_approved=False,exact_repetition_boundaries_verified=False,opened_test_arrays=0,
               limits=['Conditional on published RGB/annotation alignment and the four enumerated index hypotheses',
                       'Common interior is not a full repetition or frame-level form ground truth',
                       'Video-wide pose tracking state is retained; current and velocity source-frame support is bounded',
                       'No global subject identity proof or live acceptance; extra-person flags remain visible',
                       'Dedicated training protocol and fail-closed checkpoint metadata still required'])
    validate_core_index(index)
    cells=[]
    for partition in ['train','validation']:
        for exercise in config['supported_exercise_ids']:
            group=[b for b in bags if b['partition']==partition and b['exercise_id']==exercise]
            active=[b for b in group if b['windows']]
            cells.append(dict(partition=partition,exercise_id=exercise,references=len(group),
                              physical_repetitions=len({b['physical_rep_id'] for b in group}),
                              usable_views=len(active),windows=sum(len(b['windows']) for b in group),
                              usable_correct=sum(b['form_target']==0 for b in active),
                              usable_incorrect=sum(b['form_target']==1 for b in active),
                              extra_person_flagged_views=sum(b['source_extra_person_flag']>0 for b in group)))
    summary=dict(status='conditional_core_preparation_complete_not_training_acceptance',
                 reference_views=len(bags),physical_repetitions=len({b['physical_rep_id'] for b in bags}),
                 recordings=len(recordings),core_status_counts=dict(counts),usable_views=sum(bool(b['windows']) for b in bags),
                 windows=sum(len(b['windows']) for b in bags),empty_references_retained=sum(not b['windows'] for b in bags),
                 cells=cells,both_form_labels_with_windows_in_all_cells=all(c['usable_correct'] and c['usable_incorrect'] for c in cells),
                 exact_repetition_boundaries_verified=False,final_test_evaluated=False,opened_test_arrays=0,
                 runtime_activated=False,training_started=False,
                 source_registry_sha256=sha256(ROOT/'results/source_model_registry.json'))
    return index,summary


if __name__=='__main__':
    index,summary=build();run=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/rehab24_repetition_cores'/run;out.mkdir(parents=True)
    (out/'index.json').write_text(json.dumps(index,indent=2)+'\n')
    summary.update(run_id=run,index_path=(out/'index.json').relative_to(ROOT).as_posix(),index_sha256=sha256(out/'index.json'))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'coverage.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary['cells'][0]));writer.writeheader();writer.writerows(summary['cells'])
    (out.parent/'latest.json').write_text(json.dumps(dict(run_id=run,summary_path=(out/'summary.json').relative_to(ROOT).as_posix()),indent=2)+'\n')
    print(json.dumps(summary,indent=2))
