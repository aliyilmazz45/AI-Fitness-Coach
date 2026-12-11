"""G6 source-local grouping proposals; never final training/test approval."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_fitness_coach.data.groups import connected_groups, propose_covered_partitions


def read(name):
    with (ROOT / "results/g4_data_audit" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def link_equal(rows, field):
    buckets = defaultdict(list)
    for row in rows:
        if row.get(field): buckets[row[field]].append(row["local_path"])
    return [(values[0], item) for values in buckets.values() for item in values[1:]]


def run():
    policy_path = ROOT / "configs/split_policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    seven = read("seven_candidates.csv")
    videos = [r for r in read("video_manifest.csv") if r["source_id"] == "rehab24"]
    poses = [r for r in read("pose_array_manifest.csv") if r["coordinate_space"] == "world_xyz"]
    sitting_all = read("sitting_fingerprint_manifest.csv")
    near = read("sitting_near_duplicate_candidates.csv")
    posture_edges = (link_equal(sitting_all, "original_filename_family")
                     + link_equal(sitting_all, "pixel_sha256")
                     + [(r["path_a"], r["path_b"]) for r in near])
    posture_groups = connected_groups([r["local_path"] for r in sitting_all], posture_edges)
    rows = []
    for source, records in (("seven", seven), ("rehab24", videos), ("rehab26", poses)):
        for r in records:
            rows.append(dict(source_id=source, local_path=r["local_path"], class_id=r["exercise_id"],
                             source_subject_id=r["subject_id"],
                             group_id=r["conservative_subject_group"] if source == "seven" else r["subject_id"],
                             recording_group_id=r["capture_group_id"],
                             annotation_unit=r.get("annotation_unit", "repetition"),
                             training_approved=False))
    for r in sitting_all:
        if r["single_label_candidate"] == "True":
            rows.append(dict(source_id="sitting", local_path=r["local_path"], class_id=r["source_label"],
                             source_subject_id="unknown", group_id=posture_groups[r["local_path"]],
                             recording_group_id=r["original_filename_family"], annotation_unit="image",
                             training_approved=False))
    sources = {}
    for source in ("seven", "rehab24", "rehab26", "sitting"):
        local = [r for r in rows if r["source_id"] == source]
        partition, selection = propose_covered_partitions(local, seed=policy["seed"],
                                                          ratios=policy["target_group_ratios"])
        for r in local: r["proposed_partition"] = partition[r["group_id"]]
        classes = sorted({r["class_id"] for r in local})
        coverage = {name: dict(Counter(r["class_id"] for r in local if r["proposed_partition"] == name))
                    for name in ("train", "validation", "test")}
        missing = {name: sorted(set(classes) - set(counts)) for name, counts in coverage.items()}
        sources[source] = dict(records=len(local), groups=len(partition),
                               proposed_group_counts=dict(Counter(partition.values())),
                               proposed_class_record_counts=coverage, missing_classes=missing,
                               group_constraint_leakage=0,
                               source_subject_ids_available=source != "sitting",
                               person_independence_verified=False,
                               metadata_coverage_selection=selection,
                               source_local_only=True, training_approved=False)
        constraints = defaultdict(set)
        for r in local: constraints[r["recording_group_id"]].add(r["proposed_partition"])
        if any(len(v) > 1 for v in constraints.values()):
            raise AssertionError("Recording group crosses proposed partitions")
    # All near edges, including quarantined bridge images, enter the graph before
    # selecting single-label candidates. False-positive links are conservative.
    assigned = {r["local_path"]: r["proposed_partition"] for r in rows if r["source_id"] == "sitting"}
    if any(a in assigned and b in assigned and assigned[a] != assigned[b] for a, b in posture_edges):
        raise AssertionError("Known posture grouping edge crosses proposed partitions")
    strict_components = defaultdict(set)
    for r in rows:
        if r["source_id"] == "sitting": continue
        # This is a worst-case no-overlap-assumption feasibility check, not a
        # claim that every rehabilitation participant is the same person.
        group = ("rehab_unknown_identity_block" if r["source_id"] in {"rehab24", "rehab26"}
                 else r["group_id"])
        strict_components[r["class_id"]].add(group)
    fewer_than_three = sorted(k for k, v in strict_components.items() if len(v) < 3)
    summary = dict(status="diagnostic_proposal_not_training", seed=policy["seed"],
                   policy_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(), sources=sources,
                   assignment_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                   known_posture_graph_edges=len(posture_edges),
                   near_edges_used_conservatively_not_verified_duplicates=len(near),
                   cross_source_person_independence_verified=False, final_split_created=False,
                   training_started=False, combined_13_class_approval="blocked_unknown_rehab_identity_overlap",
                   strict_uncertainty_component_counts={k:len(v) for k,v in sorted(strict_components.items())},
                   strict_three_way_coverage_impossible_classes=fewer_than_three,
                   limitations=["Source-local participant IDs are not cross-source identity proof",
                                "Posture group proposal does not establish person/session independence",
                                "Candidate manifests include pending source-quality gates",
                                "Group-count targets are not sample-count ratios or balanced form labels"])
    target = ROOT / "results/g6_group_review"
    target.mkdir(parents=True, exist_ok=True)
    with (target / "source_local_proposals.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (target / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": run()
