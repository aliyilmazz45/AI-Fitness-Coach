"""Deterministic conservative components and review-only group partitions."""
import hashlib
import math


def connected_groups(nodes, edges):
    parent = {node: node for node in sorted(set(nodes))}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in edges:
        if a not in parent or b not in parent:
            raise ValueError("Group edge refers to an unknown record")
        left, right = sorted((find(a), find(b)))
        parent[right] = left
    members = {}
    for node in parent:
        members.setdefault(find(node), []).append(node)
    ids = {root: "component_" + hashlib.sha256("\n".join(sorted(group)).encode()).hexdigest()[:20]
           for root, group in members.items()}
    return {node: ids[find(node)] for node in parent}


def propose_partitions(group_ids, seed=42, ratios=(0.7, 0.15, 0.15)):
    """Group-count allocation only; counts/coverage still need explicit review.

    Does not assert participant identities or produce a training approval.
    """
    if len(ratios) != 3 or any(not math.isfinite(x) or x <= 0 for x in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError("Expected three positive ratios summing to one")
    groups = sorted(set(group_ids), key=lambda g: (hashlib.sha256(f"{seed}:{g}".encode()).hexdigest(), g))
    if len(groups) < 3:
        raise ValueError("At least three independent groups required for a three-way proposal")
    exact = [len(groups) * x for x in ratios]
    counts = [max(1, math.floor(x)) for x in exact]
    while sum(counts) < len(groups):
        index = max(range(3), key=lambda i: (exact[i]-counts[i], -i))
        counts[index] += 1
    while sum(counts) > len(groups):
        candidates = [i for i in range(3) if counts[i] > 1]
        index = max(candidates, key=lambda i: (counts[i]-exact[i], -i))
        counts[index] -= 1
    result = {}
    start = 0
    for name, count in zip(("train", "validation", "test"), counts):
        for group in groups[start:start+count]: result[group] = name
        start += count
    return result


def require_approved_split(manifest):
    """Fail closed on drafts, identity uncertainty or unchecked group leakage."""
    if (manifest.get("status") != "approved_for_training"
            or manifest.get("person_independence_verified") is not True
            or manifest.get("group_leakage_checks_passed") is not True):
        raise ValueError("Draft or unverified partition cannot be used as an approved training split")


def propose_covered_partitions(records, seed=42, ratios=(0.7, 0.15, 0.15), attempts=256):
    """Seek class coverage using metadata only; never consult model/test scores.

    Some source participants performed just one exercise. A random group split
    may therefore omit most classes from a holdout. Unavoidable omissions stay
    explicit rather than moving frames/recordings out of their subject group.
    """
    classes = {r['class_id'] for r in records}
    best = None
    for attempt in range(attempts):
        assignment = propose_partitions([r['group_id'] for r in records], seed + attempt, ratios)
        coverage = {name: {r['class_id'] for r in records if assignment[r['group_id']] == name}
                    for name in ('train', 'validation', 'test')}
        missing = sum(len(classes - present) for present in coverage.values())
        if best is None or missing < best[0]:
            best = (missing, assignment, attempt)
        if missing == 0: break
    if best is None: raise ValueError('At least one proposal attempt is required')
    return best[1], dict(master_seed=seed, selected_attempt=best[2], selected_seed=seed+best[2],
                         missing_class_partition_pairs=best[0], coverage_complete=best[0] == 0)
