"""Audit native capture batches on CPU and reconcile the entire frozen plan."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
from shutil import disk_usage
from time import monotonic, sleep

import numpy as np

from engine.atlas import digest
from training.front_labels import FILES, read
from training.visible_block_audit import audit, require
from training.visible_block_native import retry_file_access, write


COUNTER_FIELDS = ("by_split", "decorated_frames_by_split", "visible_geometry_observations",
                  "server_state_observations", "server_block_id_observations")
SUM_FIELDS = ("frames_checked", "valid_frames", "neighbor_shape_change_observations",
              "lighting_pairs", "verified_bytes")
MIN_FIELDS = ("smallest_edge_clearance_fraction", "smallest_mean_visible_lighting_change")
_PLAN, _SOURCE_SHA, _HISTORICAL = None, None, {}


def fingerprint(root, ids):
    """Track both the declared file digests and changes to captured file contents."""
    h = hashlib.sha256()
    for fid in ids:
        folder = root / "frames" / fid
        h.update(fid.encode())
        h.update(bytes.fromhex(digest(folder / "frame.json")))
        for name in FILES:
            stat = (folder / name).stat()
            h.update(f"{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}\n".encode())
    return h.hexdigest()


def source_sha(root):
    files = (Path(__file__), Path(__file__).with_name("visible_block_audit.py"),
             Path(__file__).with_name("visible_block_native.py"), Path(__file__).with_name("framing.py"),
             Path(__file__).with_name("front_labels.py"))
    h = hashlib.sha256()
    for file in (*files, root / "plan.json"):
        h.update(bytes.fromhex(digest(file)))
    return h.hexdigest()


def init_worker(plan, sha, historical):
    global _PLAN, _SOURCE_SHA, _HISTORICAL
    _PLAN, _SOURCE_SHA, _HISTORICAL = plan, sha, historical


def audit_batch(root, output, number, ids):
    target = output / "batches" / f"{number:04d}.json"
    before = retry_file_access(lambda: fingerprint(root, ids))
    if target.exists():
        saved = read(target)
        if saved["source_sha256"] == _SOURCE_SHA and saved["input_sha256"] == before:
            return saved
    if number in _HISTORICAL:
        previous, old_plan_sha = _HISTORICAL[number]
        prior = read(previous)
        summary = prior["summary"]
        if (prior["number"] == number and prior["input_sha256"] == before
            and summary["plan_sha256"] == old_plan_sha and not summary["failed"]
            and summary["valid_frames"] == summary["frames_checked"] == len(ids)):
            result = dict(prior, source_sha256=_SOURCE_SHA, worker_seconds=0.,
                historical_reuse=dict(receipt_sha256=digest(previous), source_sha256=prior["source_sha256"],
                                      worker_seconds=prior["worker_seconds"], plan_sha256=old_plan_sha))
            write(target,result)
            return result
    started = monotonic()
    summary = audit(root, frame_ids=ids, include_components=True, plan=_PLAN)
    after = retry_file_access(lambda: fingerprint(root, ids))
    require(after == before, f"batch {number} changed during the audit")
    result = dict(number=number, source_sha256=_SOURCE_SHA, input_sha256=after,
                  worker_seconds=monotonic()-started, summary=summary)
    write(target, result)
    return result


def combine(root, plan, receipts):
    views = [view for batch in plan["batches"] for view in batch]
    expected = Counter(view["split"] for view in views)
    layouts, families, rods = defaultdict(set), defaultdict(set), defaultdict(set)
    poses, pose_failures = {}, set()
    result = dict(dataset=root.name, plan_sha256=digest(root/"plan.json"),
                  expected_frames=plan["frame_count"], expected_by_split=dict(expected))
    result.update({field: Counter() for field in COUNTER_FIELDS})
    result.update({field: 0 for field in SUM_FIELDS})
    result.update({field: None for field in MIN_FIELDS})
    result["failed"] = {}
    for receipt in sorted(receipts, key=lambda row: row["number"]):
        summary = receipt["summary"]
        components = summary["components"]
        for field in COUNTER_FIELDS:
            result[field].update(summary[field])
        for field in SUM_FIELDS:
            result[field] += summary[field]
        for field in MIN_FIELDS:
            value = summary[field]
            if value is not None:
                result[field] = value if result[field] is None else min(result[field], value)
        result["failed"].update(summary["failed"])
        for groups, key in ((layouts,"layout_splits"),(families,"family_splits"),(rods,"lightning_rod_cases")):
            for name, values in components[key].items():
                groups[name].update(values)
        for key, pose in components["matched_poses"]:
            key = tuple(key)
            if not np.allclose(pose, poses.setdefault(key,pose), rtol=0, atol=.03):
                pose_failures.add(key)
    result.update(layouts=len(layouts), families=len(families),
                  layouts_in_multiple_splits=sorted(key for key, values in layouts.items() if len(values)>1),
                  families_in_multiple_splits=sorted(key for key, values in families.items() if len(values)>1),
                  matched_pose_failures=sorted(pose_failures), missing_receipts=len(views)-result["frames_checked"],
                  lightning_rod_cases={key: sorted(rods[key]) for key in ("server_frames","visible_frames")})
    return result


def geometry_light_coverage(plan):
    by_geometry = defaultdict(lambda: defaultdict(set))
    for batch in plan["batches"]:
        for view in batch:
            group = view["layout"],view["palette"],view["angle"]
            by_geometry[group][view["member"]].add(view["lighting"])
    counts = Counter()
    for pair in by_geometry.values():
        if set(pair) != {0,1}:
            raise ValueError("Matched geometry pair is missing a member")
        counts[str(len(pair[0] & pair[1]))] += 1
    return dict(counts)


def historical_inputs(root, plan, previous):
    if previous is None:
        return {}
    from training.visible_block_lighting_continuation import ARCHIVE, verified_plan

    pinned = verified_plan(root,plan)
    original = root/ARCHIVE/"plan-original.json"
    base = read(original)
    old_sha = digest(original)
    result = {}
    for number,(old,new) in enumerate(zip(base["batches"],plan["batches"],strict=True),1):
        path = previous/"batches"/f"{number:04d}.json"
        if old == new and all(view["id"] in pinned for view in old) and path.is_file():
            result[number] = (path,old_sha)
    return result


def run(root, out, workers, follow, previous=None):
    out.mkdir(parents=True, exist_ok=True)
    (out/"batches").mkdir(exist_ok=True)
    root = root.resolve()
    out = out.resolve()
    plan_path = root/"plan.json"
    plan = read(plan_path)
    plan_sha = digest(plan_path)
    historical = historical_inputs(root,plan,previous)
    planned = {view["id"] for group in plan["batches"] for view in group}
    require(len(planned) == sum(map(len,plan["batches"])) == plan["frame_count"],
            "duplicate or missing frozen frame IDs")
    jobs = {i:tuple(sorted(view["id"] for view in batch))
            for i,batch in enumerate(plan["batches"],1)}
    for group in plan["batches"]:
        ids = {view["id"] for view in group}
        require(all(view["parent_id"] in ids for view in group), "a matched light pair crosses batches")
    revision = source_sha(root)
    started = monotonic()
    audited = {}
    peak_bytes = 0
    def progress():
        nonlocal peak_bytes
        peak_bytes = max(peak_bytes, sum(path.stat().st_size for path in (out/"batches").glob("*.json")))
        report = dict(expected_frames=plan["frame_count"], frames_checked=sum(
            r["summary"]["frames_checked"] for r in audited.values()), audited_batches=len(audited),
            failed_frames=sum(len(r["summary"]["failed"]) for r in audited.values()),
            workers=workers, seconds=monotonic()-started, peak_cached_bytes=peak_bytes)
        write(out/"progress.json",report)
        return report
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(plan,revision,historical)) as pool:
        while True:
            ready = [(i,ids) for i,ids in jobs.items() if i not in audited and all(
                (root/"frames"/fid/"frame.json").is_file() for fid in ids)]
            pending = [pool.submit(audit_batch,root,out,i,ids) for i,ids in ready]
            for future in as_completed(pending):
                receipt = future.result()
                audited[receipt["number"]] = receipt
                state = progress()
                if state["audited_batches"] % 8 == 0 or len(audited) == len(jobs):
                    print(f"Audited {state['frames_checked']}/{state['expected_frames']} native frames",flush=True)
            report = read(root/"report.json")
            require(report["plan_sha256"] == plan_sha, "capture plan changed; use a fresh audit work directory")
            if len(audited) == len(jobs) and not report["active_attempts"]:
                # Check every current fingerprint again after production stops.
                # A replacement during the run invalidates its entire batch, including its lighting pair.
                checks = {pool.submit(fingerprint,root,jobs[i]):i for i in audited}
                stale = {checks[task] for task in as_completed(checks)
                         if task.result() != audited[checks[task]]["input_sha256"]}
                for i in stale:
                    del audited[i]
                if not stale:
                    break
                continue
            if not follow:
                progress()
                return 0
            sleep(15)
    markers = {p.parent.name for p in (root/"frames").glob("*/frame.json")}
    require(digest(plan_path) == plan_sha, "capture plan changed during the audit")
    result = combine(root,plan,audited.values())
    lighting_by_split = defaultdict(Counter)
    for batch in plan["batches"]:
        for view in batch:
            lighting_by_split[view["split"]][view["lighting"]] += 1
    result.update(batch_receipt_sha256={str(i):digest(out/"batches"/f"{i:04d}.json") for i in jobs},
                  audit_source_sha256=revision, audit_wall_seconds=monotonic()-started,
                  audit_worker_seconds=sum(row["worker_seconds"] for row in audited.values()),
                  reused_historical_batches=sum("historical_reuse" in row for row in audited.values()),
                  audit_cache_peak_bytes=peak_bytes, free_disk_bytes=disk_usage(root).free,
                  canonical_report_sha256=digest(root/"report.json"), canonical_storage_bytes=report["storage_bytes"],
                  canonical_elapsed_capture_seconds=report["elapsed_capture_seconds"],
                  lighting_by_split=dict(lighting_by_split),
                  geometry_pairs_by_shared_light_count=geometry_light_coverage(plan),
                  unexpected_receipts=sorted(markers-planned),
                  sealed_use="dataset integrity only")
    if (markers != planned or report["plan_sha256"] != result["plan_sha256"] or report["failed_frames"]
        or report["pending_frames"] or report["captured_frames"] != plan["frame_count"]
        or result["by_split"] != result["expected_by_split"] or result["by_split"] != report["captured_by_split"]
        or result["failed"] or result["layouts_in_multiple_splits"] or result["families_in_multiple_splits"]
        or result["matched_pose_failures"] or result["missing_receipts"]):
        write(out/"failed.json",result)
        return 1
    write(out/"final.json",result)
    print(f"Verified all {result['valid_frames']} frames. {out/'final.json'}",flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("work_dir",type=Path)
    parser.add_argument("--workers",type=int,choices=range(1,5),default=3)
    parser.add_argument("--follow",action="store_true",help="Continue until every frozen batch is available")
    parser.add_argument("--reuse-historical",type=Path,help="Reuse prior checks only for byte-equivalent cutover batches")
    args = parser.parse_args(argv)
    for setting in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[setting] = "1"
    return run(args.dataset,args.work_dir,args.workers,args.follow,args.reuse_historical)


if __name__ == "__main__":
    raise SystemExit(main())
