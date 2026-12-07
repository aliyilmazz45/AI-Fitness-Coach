"""Audit downloaded source CSVs only, not video/pose archives or model results."""
import collections,csv,json
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=';'))
def audit():
    reports={};checks=[]
    for source,expected,label,bad,person in [('rehab24',1072,'correctness','0','person_id'),('rehab26',1665,'correctness_score','5','person')]:
        values=rows(ROOT/f'data/raw/{source}/metadata/Segmentation.csv');counts=collections.Counter(r[label] for r in values)
        checks += [dict(name=source+'_rows',passed=len(values)==expected),dict(name=source+'_encoding',passed=set(counts)=={'1',bad}),dict(name=source+'_valid_intervals',passed=all(0<=int(r['first_frame'])<=int(r['last_frame']) for r in values)),dict(name=source+'_unique_intervals',passed=len({(r['video_id'],r['first_frame'],r['last_frame']) for r in values})==len(values))]
        grouped=collections.defaultdict(list)
        for r in values:grouped[r['exercise_id']].append(r)
        report=dict(annotation_rows=len(values),records=len({r['video_id'] for r in values}),subject_count=len({r[person] for r in values}),correct=counts['1'],incorrect=counts[bad],archive_video_count=None,corrupt_video_count=None,cross_dataset_subject_overlap='unresolved',exercises=[])
        for key,group in sorted(grouped.items()):
            report['exercises'].append(dict(source_exercise_id=key,annotation_rows=len(group),records=len({r['video_id'] for r in group}),subject_count=len({r[person] for r in group}),correct=sum(r[label]=='1' for r in group),incorrect=sum(r[label]==bad for r in group),variants=dict(collections.Counter(r.get('exercise_subtype','') for r in group))))
        if source=='rehab24':
            report['mocap_quality_flags']=dict(collections.Counter(r['mocap_erroneous'] for r in values));report['quality_flag_note']='Sensor flags are not evidence of corrupt RGB videos.'
        else:
            taxonomy=rows(ROOT/'data/raw/rehab26/metadata/Error_types.csv');legal={(r['exercise_id'],r['error_code']) for r in taxonomy};observed=collections.Counter();missing=[]
            for r in values:
                for error in [r['error_description']]+r['additional_errors'].split(','):
                    error=error.strip()
                    if not error:continue
                    if (r['exercise_id'],error) not in legal:missing.append(error)
                    observed[error]+=1
            report['error_code_counts']=dict(observed)
            checks += [dict(name='rehab26_error_taxonomy',passed=not missing,unknown_codes=sorted(set(missing))),dict(name='rehab26_832_833',passed=report['correct']==832 and report['incorrect']==833)]
        reports[source]=report
    return dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),scope_version='3.0',scope='actual source CSV metadata; archives uninspected',passed=all(c['passed'] for c in checks),datasets=reports,checks=checks)
if __name__=='__main__':
    result=audit();(ROOT/'results/annotation_audit_v3.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=result['passed'],datasets={k:{field:v[field] for field in ['annotation_rows','records','subject_count','correct','incorrect']} for k,v in result['datasets'].items()},checks=result['checks']),ensure_ascii=True,indent=2));raise SystemExit(0 if result['passed'] else 1)
