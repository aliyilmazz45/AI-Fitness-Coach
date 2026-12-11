"""Replay source/core accounting independently; no test coordinate access."""
import argparse,copy,csv,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.repetition_core import validate_core_index
from ai_fitness_coach.data.bags import validate_bag_index


def verify(summary_path):
    summary=json.loads(summary_path.read_text());index_path=ROOT/summary['index_path']
    index=json.loads(index_path.read_text());checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise ValueError('Failed: '+name)
    check('index_hash',sha256(index_path)==summary['index_sha256'])
    validate_core_index(index);check('schema_and_partition_guards',True)
    check('preparation_provenance',all(sha256(ROOT/p)==h for p,h in index['provenance_sha256'].items()))
    check('metadata_provenance',all(sha256(ROOT/p)==h for p,h in index['feature_metadata_sha256'].items()))
    check('native_cache_provenance',all(sha256(ROOT/p)==h for p,h in index['native_pose_sha256'].items()))
    check('closed_runtime_training_test',index['training_authorized_by_this_index'] is False and index['runtime_activation_allowed'] is False and index['opened_test_arrays']==0 and not summary['training_started'])
    parent_path=json.loads((ROOT/'configs/rehab24_core_protocol.json').read_text())['parent_index']
    parent=json.loads((ROOT/parent_path).read_text())
    check('recording_inventory_unchanged',{r['source_path'] for r in index['recordings']}=={r['source_path'] for r in parent['recordings']})
    with (ROOT/'data/raw/rehab24/metadata/Segmentation.csv').open(encoding='utf-8-sig',newline='') as stream:
        labels=list(csv.DictReader(stream,delimiter=';'))
    raw={(r['video_id'],int(r['first_frame']),int(r['last_frame'])):r for r in labels}
    eligible={r['source_path'] for r in index['recordings']}
    with (ROOT/'results/g4_data_audit/repetition_view_manifest.csv').open(encoding='utf-8',newline='') as stream:
        refs=[r for r in csv.DictReader(stream) if r['source_id']=='rehab24' and r['local_path'] in eligible]
    check('all_source_reference_views_retained',len(refs)==len(index['bags']) and {(r['local_path'],r['physical_rep_id']) for r in refs}=={(b['source_path'],b['physical_rep_id']) for b in index['bags']})
    replayed=0;window_count=0;hypothesis_counts=Counter();oob=[]
    for rec in index['recordings']:
        check('feature_hash_'+str(replayed),sha256(ROOT/rec['feature_path'])==rec['feature_sha256'])
        meta=json.loads((ROOT/rec['feature_metadata_path']).read_text());cfg=meta['signature']['settings']
        with np.load(ROOT/rec['native_pose_path'],allow_pickle=False) as data:times=data['timestamps_s']
        x=np.load(ROOT/rec['feature_path'],mmap_mode='r',allow_pickle=False)
        if len(times)!=rec['native_frames'] or not np.allclose(times,np.arange(len(times))/30,atol=1e-8,rtol=0):
            raise ValueError('Native timeline mismatch')
        # Independent grid and floor search, deliberately not calling core_windows.
        grid=times[0]+np.arange(len(x))/index['settings']['target_hz']
        mapping=np.searchsorted(times,grid+1e-10,side='right')-1
        ages=grid-times[mapping];usable=(mapping>=0)&(ages>=-1e-10)&(ages<=cfg['max_resample_age_s']+1e-10)
        for b in [b for b in index['bags'] if b['feature_path']==rec['feature_path']]:
            first=b['source_first_frame'];last=b['source_last_frame'];n=len(times)
            label=raw[(rec['capture_group_id'].split(':',1)[1],first,last)]
            if b['form_target']!=1-int(label['correctness']):raise ValueError('Changed raw correctness label')
            alternatives=[(first,last+1),(first-1,last),(first,last),(first-1,last-1)]
            valid=all(0<=a<z<=n for a,z in alternatives)
            if not valid:
                if b['windows']:raise ValueError('Out-of-bounds reference was repaired')
                oob.append(b['physical_rep_id']);continue
            a=max(v[0] for v in alternatives);z=min(v[1] for v in alternatives)
            expected=[]
            if a<z:
                safe=usable & (mapping-1>=a) & (mapping<z)
                pos=np.flatnonzero(safe)
                if len(pos):
                    length=index['settings']['window_frames'];stride=index['settings']['stride_frames']
                    for start in range(int(pos[0]),int(pos[-1]+1)-length+1,stride):
                        stop=start+length;piece=x[start:stop]
                        if (safe[start:stop].all() and np.isfinite(piece).all()
                                and piece[:,313].mean()>=index['settings']['minimum_normalized_fraction']
                                and piece[:,132:165].mean()>=index['settings']['minimum_mean_joint_fraction']):
                            expected.append((start,stop))
            if expected!=[(w['window_start'],w['window_stop']) for w in b['windows']]:
                raise ValueError('Window reconstruction differs')
            for w in b['windows']:
                support=mapping[w['window_start']:w['window_stop']]
                if (w['support_native_min']!=int(support.min()) or w['support_native_max']!=int(support.max())
                        or w['support_velocity_predecessor_min']!=int(support.min()-1)):
                    raise ValueError('Stored native support differs')
                for low,high in alternatives:
                    if support.min()-1<low or support.max()>=high:raise ValueError('Hypothesis support violation')
                window_count+=1
        replayed+=1
    check('all_windows_reconstructed',window_count==summary['windows'])
    check('six_unrepaired_views_three_repetitions',len(oob)==6 and len(set(oob))==3)
    check('empty_references_count',sum(not b['windows'] for b in index['bags'])==summary['empty_references_retained'])
    for cell in summary['cells']:
        bags=[b for b in index['bags'] if b['partition']==cell['partition'] and b['exercise_id']==cell['exercise_id']]
        if (len(bags)!=cell['references'] or sum(bool(b['windows']) for b in bags)!=cell['usable_views']
                or sum(bool(b['windows']) and b['form_target']==0 for b in bags)!=cell['usable_correct']
                or sum(bool(b['windows']) and b['form_target']==1 for b in bags)!=cell['usable_incorrect']):
            raise ValueError('Coverage/label accounting mismatch')
    check('all_12_form_coverage_cells_replayed',len(summary['cells'])==12)
    try:validate_bag_index(index)
    except ValueError:check('old_trainer_rejects_core_schema',True)
    else:check('old_trainer_rejects_core_schema',False)
    for flag,value in [('training_authorized_by_this_index',True),('runtime_activation_allowed',True),('opened_test_arrays',1)]:
        bad=copy.deepcopy(index);bad[flag]=value
        try:validate_core_index(bad)
        except ValueError:check('reject_'+flag,True)
        else:check('reject_'+flag,False)
    bad=copy.deepcopy(index);bag=next(b for b in bad['bags'] if b['windows']);bag['windows'][0]['support_velocity_predecessor_min']=-1
    try:validate_core_index(bad)
    except ValueError:check('reject_support_crossing_core',True)
    else:check('reject_support_crossing_core',False)
    check('source_registry_unchanged',sha256(ROOT/'results/source_model_registry.json')==summary['source_registry_sha256'])
    result=dict(passed=all(checks.values()),checks=checks,recordings_replayed=replayed,windows_replayed=window_count,
                reference_views=len(index['bags']),source_repetitions=len({b['physical_rep_id'] for b in index['bags']}),
                source_index_convention_resolved=False,opened_test_arrays=0,runtime_activated=False,
                verifier_sha256=sha256(Path(__file__)),index_sha256=sha256(index_path))
    (summary_path.parent/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);args=parser.parse_args();verify(args.summary)
