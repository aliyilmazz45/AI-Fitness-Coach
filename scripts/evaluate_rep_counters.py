"""D79 adaptive counter: TRAIN-only selection, validation report, before/after.

Protocol (fixed before looking at validation):
* Ground truth = published repetition rows (REHAB24/26 Segmentation.csv).
* A small global grid of counter settings is scored on TRAIN recordings only
  (macro mean over exercises of per-recording |pred-gt|/gt). Ties -> event F1.
* The single selected setting is replayed once on validation. Closed test is
  not part of this dataset.
* "Before" = frozen D78 predictions (results/all_counters/summary.json) scored
  against the same raw source counts.
* Seven has no repetition GT: only count distributions are reported.
"""
from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
import math
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_fitness_coach.analysis.adaptive_counter import AdaptiveCounterSettings, AdaptiveRepCounter  # noqa: E402
from ai_fitness_coach.analysis.rep_signals import exercise_channels  # noqa: E402

DATA = ROOT / "data/interim/rep_dataset/recordings.pkl"
OUT = ROOT / "results/rep_counter_d79"
MATCH_TOLERANCE_S = 0.5
_SIGNALS = None


def full_pose(rec):
    world = np.full((len(rec["world"]), 33, 4), np.nan, dtype=np.float64)
    world[:, rec["joints"]] = rec["world"]
    return world


def precompute(recordings, thresholds):
    table = {}
    for i, rec in enumerate(recordings):
        world = full_pose(rec)
        for v in thresholds:
            table[(i, v)] = exercise_channels(rec["exercise_id"], world, visibility_threshold=v)
    return table


def run_counter(exercise_id, channels, times, settings):
    counter = AdaptiveRepCounter(exercise_id, settings)
    names = list(channels)
    arrays = [channels[n] for n in names]
    for k, t in enumerate(times):
        counter.update({n: (None if math.isnan(a[k]) else float(a[k])) for n, a in zip(names, arrays)}, float(t))
    return counter.events


def match_events(events, reps):
    used = set(); tp = 0
    for e in events:
        for j, r in enumerate(reps):
            if j in used:
                continue
            if r["start_s"] - MATCH_TOLERANCE_S <= e.completed_s <= r["end_s"] + MATCH_TOLERANCE_S:
                used.add(j); tp += 1; break
    return tp


def score(rows):
    """rows: list of dict(exercise_id, gt, pred, tp)."""
    per = defaultdict(list)
    for r in rows:
        per[r["exercise_id"]].append(r)
    out = {}
    for eid, items in sorted(per.items()):
        err = np.array([r["pred"] - r["gt"] for r in items], dtype=float)
        gt = np.array([r["gt"] for r in items], dtype=float)
        pred = np.array([r["pred"] for r in items], dtype=float)
        tp = np.array([r.get("tp", np.nan) for r in items], dtype=float)
        precision = float(np.nansum(tp) / max(pred.sum(), 1)) if np.isfinite(tp).all() else None
        recall = float(np.nansum(tp) / max(gt.sum(), 1)) if np.isfinite(tp).all() else None
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if precision is not None else None)
        out[eid] = dict(recordings=len(items), gt_total=int(gt.sum()), pred_total=int(pred.sum()),
                        MAE=float(np.mean(np.abs(err))), RMSE=float(np.sqrt(np.mean(err ** 2))),
                        normalized_MAE=float(np.mean(np.abs(err) / np.maximum(gt, 1))),
                        exact=float(np.mean(err == 0)), off_by_one=float(np.mean(np.abs(err) <= 1)),
                        event_precision=precision, event_recall=recall, event_F1=f1)
    return out


def _init(path):
    global _SIGNALS
    with open(path, "rb") as f:
        _SIGNALS = pickle.load(f)


def evaluate_config(args):
    cfg_id, cfg = args
    settings = AdaptiveCounterSettings(**cfg)
    rows = []
    for item in _SIGNALS["items"]:
        channels = _SIGNALS["signals"][(item["i"], cfg["visibility_threshold"])]
        events = run_counter(item["exercise_id"], channels, item["times"], settings)
        rows.append(dict(exercise_id=item["exercise_id"], gt=item["gt"], pred=len(events),
                         tp=match_events(events, item["reps"])))
    per = score(rows)
    objective = float(np.mean([v["normalized_MAE"] for v in per.values()]))
    f1 = float(np.mean([v["event_F1"] for v in per.values()]))
    return cfg_id, cfg, objective, f1, per


def grid():
    keys = ["visibility_threshold", "low_fraction", "high_fraction", "envelope_decay_per_s", "amplitude_scale", "smoothing_tau_s"]
    vis = [0.0, 0.3, 0.6]
    bands = [(0.3, 0.7), (0.2, 0.6), (0.35, 0.65), (0.25, 0.75)]
    decay = [0.04, 0.1, 0.2]
    amp = [0.5, 0.75, 1.0]
    tau = [0.08, 0.15, 0.25]
    configs = []
    for v, (lo, hi), d, a, t in itertools.product(vis, bands, decay, amp, tau):
        configs.append(dict(zip(keys, [v, lo, hi, d, a, t])))
    return configs


def before_scores(recordings):
    """Frozen D78 predictions vs raw source repetition counts (validation)."""
    old = json.loads((ROOT / "results/all_counters/summary.json").read_text(encoding="utf-8"))
    gt_by_path = {r["source_path"]: len(r["reps"]) for r in recordings if r["reps"] is not None}
    rows = []
    for eid, res in old["results"].items():
        for rec in res["records"]:
            if rec["source_path"] in gt_by_path:
                rows.append(dict(exercise_id=eid, gt=gt_by_path[rec["source_path"]],
                                 pred=rec["total"] if rec["total"] is not None else 0, source_path=rec["source_path"],
                                 none_prediction=rec["total"] is None))
    return rows


def main():
    with open(DATA, "rb") as f:
        data = pickle.load(f)
    recordings = data["recordings"]
    labelled = [r for r in recordings if r["reps"] is not None]
    configs = grid()
    thresholds = sorted({c["visibility_threshold"] for c in configs})
    print("labelled recordings", len(labelled), "configs", len(configs), flush=True)
    signals = precompute(labelled, thresholds)
    train_items = [dict(i=i, exercise_id=r["exercise_id"], times=r["times"], gt=len(r["reps"]), reps=r["reps"])
                   for i, r in enumerate(labelled) if r["partition"] == "train"]
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_train_signals.pkl"
    with open(tmp, "wb") as f:
        pickle.dump(dict(items=train_items, signals={k: v for k, v in signals.items()
                                                     if labelled[k[0]]["partition"] == "train"}), f)
    with Pool(max(1, (os.cpu_count() or 2) - 2), initializer=_init, initargs=(str(tmp),)) as pool:
        results = pool.map(evaluate_config, list(enumerate(configs)), chunksize=4)
    tmp.unlink()
    results.sort(key=lambda r: (r[2], -r[3]))
    best_id, best_cfg, best_obj, best_f1, best_train = results[0]
    print("best TRAIN config", best_cfg, "normMAE", round(best_obj, 4), "F1", round(best_f1, 4), flush=True)

    settings = AdaptiveCounterSettings(**best_cfg)
    val_rows, val_records = [], []
    for i, r in enumerate(labelled):
        if r["partition"] != "validation":
            continue
        events = run_counter(r["exercise_id"], signals[(i, best_cfg["visibility_threshold"])], r["times"], settings)
        tp = match_events(events, r["reps"])
        val_rows.append(dict(exercise_id=r["exercise_id"], gt=len(r["reps"]), pred=len(events), tp=tp))
        val_records.append(dict(source_path=r["source_path"], exercise_id=r["exercise_id"], gt=len(r["reps"]),
                                pred=len(events), matched=tp))
    after = score(val_rows)
    before_rows = before_scores(labelled)
    before = score([dict(r, tp=np.nan) for r in before_rows])
    # Same-recording comparison: restrict "after" to the recordings D78 scored.
    scored_paths = {r["source_path"] for r in before_rows}
    after_same = score([row for row, rec in zip(val_rows, val_records) if rec["source_path"] in scored_paths])

    seven = defaultdict(list)
    for i, r in enumerate(recordings):
        if r["source_id"] != "seven" or r["partition"] != "validation":
            continue
        ch = exercise_channels(r["exercise_id"], full_pose(r), visibility_threshold=best_cfg["visibility_threshold"])
        seven[r["exercise_id"]].append(len(run_counter(r["exercise_id"], ch, r["times"], settings)))
    seven_stats = {e: dict(videos=len(v), zero_count_videos=int(sum(x == 0 for x in v)), median=float(np.median(v)),
                           p10=float(np.quantile(v, .1)), p90=float(np.quantile(v, .9)), counts=v)
                   for e, v in sorted(seven.items())}

    report = dict(schema="adaptive_counter_d79_v1", checked_at_utc=datetime.now(timezone.utc).isoformat(),
                  dataset=str(DATA.relative_to(ROOT)), match_tolerance_s=MATCH_TOLERANCE_S,
                  selection="TRAIN only: macro mean per-recording |pred-gt|/gt; tie -> event F1",
                  grid_size=len(configs), selected_settings=best_cfg, train_objective=best_obj, train_event_F1=best_f1,
                  train_per_exercise=best_train, validation_after=after, validation_after_same_recordings=after_same,
                  validation_before_D78=before, validation_records=val_records,
                  top10_train=[dict(cfg=c, objective=o, f1=f) for _, c, o, f, _ in results[:10]],
                  seven_validation_count_distribution=seven_stats, test_partition_used=False,
                  limitations=["REHAB24 rows are source annotations whose exact boundary convention is conditional",
                               "REHAB26 camera views share the same physical repetitions",
                               "Seven (E02-E07) has no repetition ground truth; distributions only",
                               "Single global setting; min_amplitude priors per exercise are biomechanical, not fitted"])
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nVALIDATION (same recordings)  exercise | before MAE | after MAE | after exact | after F1")
    for eid in sorted(set(before) | set(after_same)):
        b, a = before.get(eid), after_same.get(eid)
        print(eid, "|", b and round(b["MAE"], 2), "|", a and round(a["MAE"], 2), "|", a and round(a["exact"], 2),
              "|", a and a["event_F1"] and round(a["event_F1"], 3), "| gt", a and a["gt_total"], "pred", a and a["pred_total"])
    print("seven", {e: (s["median"], s["zero_count_videos"]) for e, s in seven_stats.items()})


if __name__ == "__main__":
    main()
