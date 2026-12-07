"""Derived G4 candidates/quarantine only; raw files and source labels stay intact."""
from collections import defaultdict,Counter
import csv
import hashlib
import json
from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT / "results/g4_data_audit"


def read(name):
    with (AUDIT/name).open(encoding="utf-8",newline="") as handle:
        return list(csv.DictReader(handle))


def write(name,rows):
    if rows:
        with (AUDIT/name).open("w",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)


def classify_duplicates(rows):
    """Conflicting labels quarantine the whole byte-identical group."""
    groups=defaultdict(list)
    for row in rows:
        groups[row["sha256"]].append(row)
    status={}
    for digest,group in groups.items():
        if not digest:
            for row in group: status[row["local_path"]]="missing_hash"
            continue
        classes={r["exercise_id"] for r in group}
        forms={r["form_label"] for r in group}
        reason=("conflicting_exercise_and_form" if len(classes)>1 and len(forms)>1 else
                "conflicting_exercise" if len(classes)>1 else
                "conflicting_form" if len(forms)>1 else "")
        if reason:
            for row in group: status[row["local_path"]]=reason
        else:
            paths=sorted(r["local_path"] for r in group)
            for index,path in enumerate(paths):
                status[path]="source_candidate" if index==0 else "redundant_exact_copy"
    return status


def conservative_subject_groups(rows):
    # A duplicate under different subject IDs is a leakage constraint, not identity proof.
    parent={r["subject_id"]:r["subject_id"] for r in rows}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    grouped=defaultdict(list)
    for row in rows:
        if row["sha256"]: grouped[row["sha256"]].append(row["subject_id"])
    for ids in grouped.values():
        for subject in ids[1:]:
            a,b=sorted((find(ids[0]),find(subject))); parent[b]=a
    members=defaultdict(list)
    for subject in parent: members[find(subject)].append(subject)
    ids={root:"seven_content_subject_group_"+hashlib.sha256(";".join(sorted(group)).encode()).hexdigest()[:12]
         for root,group in members.items()}
    return {s:ids[find(s)] for s in parent},[
        dict(group_id=ids[root],source_subject_ids=";".join(sorted(group)),
             evidence="same video bytes under different source IDs; conservative split constraint, not verified human identity")
        for root,group in members.items() if len(group)>1]


def full_decode_count(path):
    capture=cv2.VideoCapture(str(path))
    if not capture.isOpened(): raise RuntimeError(f"Cannot open flagged clip {path}")
    count=0
    try:
        while True:
            ok,frame=capture.read()
            if not ok: break
            if frame is None or not frame.size: raise RuntimeError(f"Invalid decoded frame {path}")
            count+=1
    finally:
        capture.release()
    return count


def main():
    all_videos=read("video_manifest.csv")
    seven=[r for r in all_videos if r["source_id"]=="seven"]
    status=classify_duplicates(seven)
    subject_groups,links=conservative_subject_groups(seven)
    candidates=[]; quarantine=[]; redundant=[]
    for original in seven:
        row=dict(original,quality_status=status[original["local_path"]],
                 conservative_subject_group=subject_groups[original["subject_id"]])
        if row["decode_probe"]!="pass": row["quality_status"]="failed_decode_probe"
        if row["quality_status"]=="source_candidate": candidates.append(row)
        elif row["quality_status"]=="redundant_exact_copy": redundant.append(row)
        else: quarantine.append(row)
    write("seven_candidates.csv",candidates)
    write("seven_quarantine.csv",quarantine)
    write("seven_redundant_exact_copies.csv",redundant)
    write("seven_subject_content_constraints.csv",links)
    reps=read("repetition_view_manifest.csv")
    flagged=[dict(r,quality_status="hold_until_source_frame_index_and_length_resolved")
             for r in reps if r["interval_check"]!="in_bounds"]
    write("repetition_view_quarantine.csv",flagged)
    decoded={}
    for row in flagged:
        path=row["local_path"]
        if path not in decoded:
            count=full_decode_count(ROOT / path)
            decoded[path]=dict(reported_frames=int(row["asset_frames"]),
                               sequential_decoded_frames=count,full_decode_performed=True)
    for row in flagged:
        row["sequential_decoded_frames"]=decoded[row["local_path"]]["sequential_decoded_frames"]
    write("repetition_view_quarantine.csv",flagged)
    summary=dict(seven_raw_videos=len(seven),seven_candidate_videos=len(candidates),
        seven_quarantined_videos=len(quarantine),seven_redundant_exact_copies=len(redundant),
        seven_quarantine_reasons=dict(Counter(r["quality_status"] for r in quarantine)),
        seven_candidate_class_counts=dict(Counter(r["exercise_id"] for r in candidates)),
        seven_conservative_subject_groups=len(set(subject_groups.values())),
        seven_source_subject_ids=len(subject_groups),
        seven_multi_id_constraint_groups=links,
        flagged_repetition_views=len(flagged),flagged_physical_repetitions=len({r["physical_rep_id"] for r in flagged}),
        flagged_rgb_full_decode=decoded,
        raw_files_modified=False,source_labels_changed=False,training_started=False,
        approval_scope="source candidates only; not final train/validation/test or model-ready approval",
        pending=["Seven source video labels remain weak/video-level",
                 "REHAB24 indexing convention; no silent boundary clipping",
                 "Sitting near-duplicate/person groups",
                 "REHAB24/REHAB26 participant overlap evidence"])
    assert len(candidates)+len(quarantine)+len(redundant)==len(seven)
    assert {r["exercise_id"] for r in candidates}=={r["exercise_id"] for r in seven}
    (AUDIT/"quality_gates.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k not in {"seven_multi_id_constraint_groups","flagged_rgb_full_decode"}},indent=2))


if __name__=="__main__":
    main()
