"""Replace the frozen current dataset's historical dusk exposures with afternoon."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
from time import monotonic

from engine.atlas import digest
from training.front_labels import FILES, read
from training.visible_block_lighting_continuation import relight, snapshot, verified_plan
from training.visible_block_native import replacement_skylight_corrections, retry_file_access, write
from training.visible_block_recipes import CLOCK


ARCHIVE = "lighting-dusk-replacement-v2"
SCHEMA = "visible-block-dusk-replacement/v2"


def derive(base, pinned, before_sha, pins_sha, dusk_sha):
    old = [row for batch in base["batches"] for row in batch]
    mapping = {row["id"]:relight(row,"afternoon")["id"] for row in old if row["lighting"] == "dusk"}
    ids = {row["id"] for row in old}
    if (len(old) != len(ids) or mapping.keys() & pinned.keys() or pinned.keys() - ids
        or set(mapping.values()) & ids or len(set(mapping.values())) != len(mapping)):
        raise ValueError("Replacement would collide with or modify an admitted non-dusk frame")
    batches = [
        [relight(row,"afternoon") if row["id"] in mapping else row for row in batch]
        for batch in base["batches"]
    ]
    targets = set(mapping.values())
    replaced = [row for batch in batches for row in batch if row["id"] in targets]
    by_id = {row["id"]:row for batch in batches for row in batch}
    if any(by_id[row["parent_id"]]["lighting"] != "noon" or row["parent_id"] not in pinned for row in replaced):
        raise ValueError("A dusk replacement must keep its admitted noon reference")
    state = dict(schema=SCHEMA, archive=ARCHIVE, prior_plan_sha256=before_sha,
                 pinned_receipts_sha256=pins_sha, dusk_receipts_sha256=dusk_sha)
    return dict(base,batches=batches,dusk_replacement=state), mapping


def verify_plan(root, plan, expected_original=None):
    archive = root/ARCHIVE
    before, pins, dusk = (archive/name for name in
                         ("plan-before-replacement.json","non-dusk-receipts.json","dusk-receipts.json"))
    base, pinned, retired = (read(p) for p in (before,pins,dusk))
    verified_plan(root,base,expected_original)
    expected, mapping = derive(base,pinned,digest(before),digest(pins),digest(dusk))
    if expected != plan or read(archive/"id-mapping.json") != mapping or mapping.keys() != retired.keys():
        raise ValueError("Active dusk replacement differs from its prepared plan")
    return pinned


def safe_child(parent, fid, *, exists=True):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",fid):
        raise ValueError(f"Invalid capture frame ID {fid!r}")
    path = parent/fid
    resolved = path.resolve(strict=exists)
    if resolved.parent != parent or path.is_symlink():
        raise ValueError(f"Frame path leaves its intended scope: {path}")
    return path


def activate(root, expected_dusk=3936):
    from training.visible_block_capture import CaptureProgress, writer_lock

    archive = root/ARCHIVE
    prepared = archive/"prepared.json"
    recovery = archive/"recovery"
    plan_file = root/"plan.json"
    with writer_lock(root):
        current = read(plan_file)
        if "dusk_replacement" in current:
            verify_plan(root,current)
            return read(prepared)
        verified_plan(root,current)
        before = archive/"plan-before-replacement.json"
        pins_path, dusk_path = (archive/name for name in ("non-dusk-receipts.json","dusk-receipts.json"))
        if not prepared.exists():
            captures, report = snapshot(root,current)
            dusk_ids = {v["id"] for batch in current["batches"] for v in batch if v["lighting"] == "dusk"}
            if len(dusk_ids) != expected_dusk or dusk_ids - captures.keys():
                raise ValueError("Unexpected dusk frame count in the current dataset")
            archive.mkdir(exist_ok=True)
            recovery.mkdir(exist_ok=True)
            original_bytes = plan_file.read_bytes()
            if before.exists() and before.read_bytes() != original_bytes:
                raise ValueError("Prepared dusk replacement base plan changed")
            if not before.exists():
                tmp = before.with_suffix(".tmp")
                tmp.write_bytes(original_bytes)
                tmp.replace(before)
            pinned = {fid:sha for fid,sha in captures.items() if fid not in dusk_ids}
            retired = {fid:dict(receipt_sha256=captures[fid],frame=read(root/"frames"/fid/"frame.json"))
                       for fid in sorted(dusk_ids)}
            write(pins_path,pinned)
            write(dusk_path,retired)
            next_plan, mapping = derive(current,pinned,digest(before),digest(pins_path),digest(dusk_path))
            write(archive/"id-mapping.json",mapping)
            write(archive/"plan-effective.json",next_plan)
            write(archive/"pre-replacement-capture-report.json",report)
            verify_plan(root,next_plan)
            proof = dict(schema=SCHEMA, original_sha256=digest(before), effective_sha256=digest(archive/"plan-effective.json"),
                         retained_frames=len(pinned), retired_dusk_frames=len(retired),
                         preexisting_daytime_pending=current["frame_count"]-len(captures),
                         replacements_by_split=Counter(v["frame"]["split"] for v in retired.values()))
            write(prepared,proof)
        proof = read(prepared)
        next_plan = read(archive/"plan-effective.json")
        if digest(plan_file) != proof["original_sha256"] or digest(archive/"plan-effective.json") != proof["effective_sha256"]:
            raise ValueError("Interrupted dusk replacement differs from the prepared plans")
        pinned = verify_plan(root,next_plan)
        retired = read(dusk_path)
        frames = (root/"frames").resolve(strict=True)
        quarantine = recovery.resolve(strict=True)
        if frames.parent != root or quarantine.parent != archive.resolve(strict=True):
            raise ValueError("Replacement paths leave their intended dataset scope")
        for fid,old in retired.items():
            existing, saved = (safe_child(parent,fid,exists=False) for parent in (frames,quarantine))
            if existing.exists() == saved.exists():
                raise ValueError(f"Expected exactly one copy of dusk frame {fid}")
            source = existing if existing.exists() else saved
            if digest(source/"frame.json") != old["receipt_sha256"]:
                raise ValueError(f"Dusk receipt changed for {fid}")
            if source == existing:
                retry_file_access(lambda: existing.rename(saved))
        write(plan_file,next_plan)
        if digest(plan_file) != proof["effective_sha256"]:
            raise ValueError("Published replacement plan differs from its proven digest")
        report = read(archive/"pre-replacement-capture-report.json")
        CaptureProgress(root,next_plan,set(pinned),report).publish(force=True)
        return proof


def compare_frame(client_sha, candidate, old, view, original):
    from training.visible_block_audit import check_frame
    from training.visible_block_capture import is_complete

    row = read(candidate/"frame.json")
    if not is_complete(candidate,view,client_sha):
        raise ValueError(f"Incomplete afternoon replacement {view['id']}")
    framing, _, world, pose = check_frame(candidate,row)
    old_pose = read(original/"camera.json")
    old_labels, labels = (read(directory/"labels.json") for directory in (original,candidate))
    corrections = row.get("replacement_skylight_corrections", [])
    old_world = read(original/"world-readback.json")
    same_readback = (replacement_skylight_corrections(old_world, world) == corrections
                     if corrections else old_world == world)
    if (pose["clock_ticks"] % 24000 != CLOCK["afternoon"] or
        any(old_pose.get(key) != pose.get(key) for key in old_pose.keys() | pose.keys()
            if key not in ("id","clock_ticks")) or framing != old["framing"] or
        not same_readback or row["files"]["labels.npz"] != old["files"]["labels.npz"] or
        dict(old_labels,frame_id=row["id"]) != labels or row["parent_id"] != old["parent_id"] or
        row["files"]["rgb.png"] == old["files"]["rgb.png"]):
        raise ValueError(f"Afternoon replacement differs beyond exposure: {view['id']}")
    return dict(new_id=row["id"], receipt_sha256=digest(candidate/"frame.json"), files=row["files"],
                split=row["split"], actual_clock_ticks=pose["clock_ticks"],
                noon_mean_visible_rgb_delta=row["mean_abs_visible_rgb_change_from_noon"],
                pose_readback_labels_ownership_equal=not corrections,
                verified_open_sky_corrections=corrections)


def compare_pair(task):
    fid, client_sha, candidate, old, view, original = task
    if (digest(original/"frame.json") != old["receipt_sha256"] or any(
        digest(original/name) != old["frame"]["files"][name] for name in FILES
    )):
        raise ValueError(f"Corrupted staged dusk evidence: {fid}")
    return fid,compare_frame(client_sha,candidate,old["frame"],view,original)


def cleanup(root, audit_path, workers=1):
    from training.visible_block_capture import writer_lock

    archive = root/ARCHIVE
    with writer_lock(root):
        plan = read(root/"plan.json")
        pinned = verify_plan(root,plan)
        report = read(root/"report.json")
        audit = read(audit_path)
        if (report["active_attempts"] or report["pending_frames"] or report["failed_frames"] or
            report["captured_frames"] != plan["frame_count"] or
            report["plan_sha256"] != audit["plan_sha256"] or report["plan_sha256"] != digest(root/"plan.json") or
            audit["valid_frames"] != plan["frame_count"] or audit["failed"] or
            audit["by_split"] != report["captured_by_split"]):
            raise ValueError("A complete passing integrity audit is required before deleting staged dusk payloads")
        archived = read(archive/"dusk-receipts.json")
        mapping = read(archive/"id-mapping.json")
        by_id = {v["id"]:v for batch in plan["batches"] for v in batch}
        frames = (root/"frames").resolve(strict=True)
        recovery = (archive/"recovery").resolve(strict=True)
        if frames.parent != root or recovery.parent != archive.resolve(strict=True):
            raise ValueError("Cleanup paths leave their intended dataset scope")
        if any((frames/fid).exists() for fid in mapping) or any(
            digest(frames/fid/"frame.json") != expected for fid,expected in pinned.items()
        ):
            raise ValueError("Active dusk or changed retained receipts prevent cleanup")
        evidence = archive/"verified-replacements.json"
        if not evidence.exists():
            start = monotonic()
            tasks = [(fid,plan["client_sha256"],safe_child(frames,new),archived[fid],by_id[new],
                      safe_child(recovery,fid)) for fid,new in mapping.items()]
            if workers == 1:
                verified = dict(map(compare_pair,tasks))
            else:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    verified = dict(pool.map(compare_pair,tasks,chunksize=8))
            write(evidence,dict(plan_sha256=report["plan_sha256"],audit_sha256=digest(audit_path),
                replaced_frames=len(verified),retained_frames=len(pinned),seconds=monotonic()-start,
                frames_with_open_sky_corrections=sorted(fid for fid,row in verified.items()
                                                        if row.get("verified_open_sky_corrections")),
                by_split=Counter(row["split"] for row in verified.values()),per_id=verified))
        previous = read(evidence)
        if (previous["plan_sha256"] != report["plan_sha256"] or previous["per_id"].keys() != mapping.keys()
            or any(digest(frames/row["new_id"]/"frame.json") != row["receipt_sha256"]
                   for row in previous["per_id"].values())):
            raise ValueError("Replacement verification changed before cleanup")
        for fid in mapping:
            original = safe_child(recovery,fid,exists=False)
            if original.exists():
                retry_file_access(lambda: shutil.rmtree(original))
        remaining = sorted(path.name for path in recovery.iterdir())
        proof = dict(deleted_dusk_payloads=len(mapping),retained_frame_receipts=len(pinned),
                     verified_replacements_sha256=digest(evidence),remaining_recovery_entries=remaining)
        if remaining:
            raise ValueError(f"Unexpected recovery entries preserved: {remaining[:3]}")
        write(archive/"cleanup.json",proof)
        return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("activate","cleanup"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--workers",type=int,choices=range(1,5),default=3)
    args = parser.parse_args(argv)
    if args.mode == "cleanup" and args.audit is None:
        parser.error("cleanup requires the complete --audit receipt")
    root = args.root.resolve(strict=True)
    for setting in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[setting] = "1"
    info = activate(root) if args.mode == "activate" else cleanup(root,args.audit,args.workers)
    print(json.dumps(info,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
