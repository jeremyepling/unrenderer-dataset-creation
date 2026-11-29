"""Freeze morning/afternoon continuation without replacing admitted capture assets."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from engine.atlas import digest
from training.front_labels import read
from training.visible_block_native import write
from training.visible_block_recipes import CLOCK


ARCHIVE = "lighting-continuation-v1"
ALLOWED = ("morning", "afternoon")


def relight(view, lighting):
    prefix, separator, suffix = view["id"].rpartition("-")
    if not separator or suffix != view["lighting"]:
        raise ValueError(f"Unexpected view name {view['id']}")
    return dict(view, id=f"{prefix}-{lighting}", lighting=lighting, clock_ticks=CLOCK[lighting])


def derive(base, pinned, original_sha, pins_sha):
    batches, replacements = [], {}
    for batch in base["batches"]:
        groups = defaultdict(list)
        for view in batch:
            groups[view["parent_id"]].append(view)
        changed = []
        for parent_id, rows in groups.items():
            if len(rows) != 2 or rows[0]["id"] != parent_id or rows[0]["lighting"] == rows[1]["lighting"]:
                raise ValueError(f"Expected a two-view historical lighting pair at {parent_id}")
            parent, second = rows
            captured = [row for row in rows if row["id"] in pinned]
            if len(captured) == 2:
                changed.extend(rows)
                continue
            if captured:
                reference = captured[0]
                if reference["id"] != parent_id:
                    raise ValueError(f"Historical secondary lacks its admitted reference: {reference['id']}")
                light = second["lighting"]
                if light not in ALLOWED:
                    light = next(light for light in reversed(ALLOWED) if light != reference["lighting"])
                new = relight(second,light)
                changed.extend((reference, dict(new, parent_id=reference["id"])))
                replacements[second["id"]] = new["id"]
                continue
            # Keep the already planned morning or afternoon ID where available.
            originals = (second,parent) if second["lighting"] == "morning" else (parent,second)
            morning, afternoon = (relight(row, light) for row,light in zip(originals,ALLOWED))
            changed.extend((dict(morning,parent_id=morning["id"]),dict(afternoon,parent_id=morning["id"])))
            replacements.update((old["id"],new["id"]) for old,new in zip(originals,(morning,afternoon)))
        batches.append(changed)
    old = {row["id"]:row for batch in base["batches"] for row in batch}
    fresh = {row["id"]:row for batch in batches for row in batch}
    if (len(old) != len(fresh) or len(old) != len(pinned)+len(replacements)
        or pinned.keys() - old.keys() or any(fresh.get(fid) != old[fid] for fid in pinned)
        or len(set(replacements.values())) != len(replacements)
        or any(fresh[fid]["lighting"] not in ALLOWED for fid in replacements.values())):
        raise ValueError("Lighting continuation changed a captured row or collided with a frozen view")
    state = dict(schema="visible-block-lighting-continuation/v1", archive=ARCHIVE,
                 original_sha256=original_sha, pinned_receipts_sha256=pins_sha)
    return dict(base,batches=batches,lighting_continuation=state), replacements


def verified_plan(root, effective, expected_original=None):
    if "dusk_replacement" in effective:
        from training.visible_block_dusk_replacement import verify_plan

        return verify_plan(root,effective,expected_original)
    state = effective["lighting_continuation"]
    archive = root / ARCHIVE
    original, pins = archive / "plan-original.json", archive / "admitted-receipts.json"
    base, pinned = read(original), read(pins)
    derived, mapping = derive(base,pinned,digest(original),digest(pins))
    if (derived != effective or read(archive/"id-mapping.json") != mapping
        or (expected_original is not None and base != expected_original)):
        raise ValueError("Active lighting plan differs from its archived recipe or frozen continuation")
    return pinned


def snapshot(root, base):
    views = {row["id"]:row for batch in base["batches"] for row in batch}
    admitted = {p.parent.name:p for p in (root/"frames").glob("*/frame.json")}
    if admitted.keys() - views.keys():
        raise ValueError("Unexpected admitted frame outside original plan")
    count = Counter(views[fid]["split"] for fid in admitted)
    report = read(root/"report.json")
    if report["active_attempts"] or report["captured_by_split"] != count or report["captured_frames"] != len(admitted):
        raise ValueError("Final native capture report does not reconcile with admitted receipts")
    pins = {}
    for fid,p in sorted(admitted.items()):
        row = read(p)
        view = views[fid]
        if (any(row.get(k) != v for k,v in view.items()) or row.get("client_sha256") != base["client_sha256"]
            or row.get("profile") != base["profile"] or not row.get("framing",{}).get("accepted")):
            raise ValueError(f"Admitted frame differs from the frozen view: {fid}")
        pins[fid] = digest(p)
    return pins, report


def summarize(root, effective, pinned, mapping):
    rows = [view for batch in effective["batches"] for view in batch]
    rows_by_id = {view["id"]:view for view in rows}
    historical = [view for view in rows if view["id"] in pinned]
    dusk = [view for view in historical if view["lighting"] == "dusk"]
    afternoon = {view["id"].rsplit("-",1)[0] for view in historical if view["lighting"] == "afternoon"}
    dusk_keys = {view["id"].rsplit("-",1)[0] for view in dusk}
    return dict(dataset=str(root), admission_count=len(pinned), pending_count=len(mapping),
                historical_light_counts=Counter(v["lighting"] for v in historical),
                historical_dusk_by_split=Counter(v["split"] for v in dusk),
                historical_dusk_unique_scene_poses=len(dusk_keys),
                historical_dusk_with_admitted_afternoon=len(dusk_keys & afternoon),
                future_light_counts=Counter(v["lighting"] for v in rows if v["id"] not in pinned),
                partial_pairs=Counter(f"{rows_by_id[v['parent_id']]['lighting']}+{v['lighting']}"
                    for v in rows if v["id"] not in pinned and v["parent_id"] in pinned),
                frame_count=len(rows), by_split=Counter(v["split"] for v in rows),
                replaced_ids=sum(old != new for old,new in mapping.items()))


def prepare(root, base, pinned):
    archive = root/ARCHIVE
    original, pins = archive/"plan-original.json", archive/"admitted-receipts.json"
    if pins.exists() and read(pins) != pinned:
        raise ValueError("Admitted receipts changed since the prepared continuation")
    write(pins,pinned)
    effective, mapping = derive(base,pinned,digest(original),digest(pins))
    write(archive/"id-mapping.json",mapping)
    write(archive/"plan-effective.json",effective)
    verified_plan(root,effective,base)
    info = summarize(root,effective,pinned,mapping)
    info.update(original_plan_sha256=digest(original),effective_plan_sha256=digest(archive/"plan-effective.json"),
                admitted_receipts_sha256=digest(pins))
    write(archive/"receipt.json",info)
    write(root/"plan.json",effective)
    if digest(root/"plan.json") != info["effective_plan_sha256"]:
        raise ValueError("Effective plan changed during activation")
    return effective, info


def fresh_plan(root, base):
    """Start a new canonical root with the allowed exposures from its first view."""
    archive = root/ARCHIVE
    archive.mkdir(exist_ok=True)
    original = archive/"plan-original.json"
    if original.exists() and read(original) != base:
        raise ValueError("Prepared capture recipe differs from the requested fresh plan")
    if not original.exists():
        write(original,base)
    effective, _ = prepare(root,base,{})
    return effective


def activate(root, preview=False):
    from training.visible_block_capture import CaptureProgress, writer_lock

    plan_path = root/"plan.json"
    archive = root/ARCHIVE
    with writer_lock(root):
        base = read(plan_path)
        if "lighting_continuation" in base:
            pinned = verified_plan(root,base)
            mapping = read(archive/"id-mapping.json")
            return summarize(root,base,pinned,mapping)
        if base["suite"] != "full":
            raise ValueError("Use the canonical frozen full capture")
        old_sha = digest(plan_path)
        pinned, report = snapshot(root,base)
        if report["plan_sha256"] != old_sha:
            raise ValueError("Stopped report differs from its original plan")
        if preview:
            effective, mapping = derive(base,pinned,old_sha,"preview")
            return summarize(root,effective,pinned,mapping)
        archive.mkdir(exist_ok=True)
        original = archive/"plan-original.json"
        if not original.exists():
            temporary = original.with_suffix(".tmp")
            temporary.write_bytes(plan_path.read_bytes())
            temporary.replace(original)
        if digest(original) != old_sha:
            raise ValueError("Existing original archive differs from the active plan")
        effective, info = prepare(root,base,pinned)
        mapping = read(archive/"id-mapping.json")
        report["failed_frames"] = {mapping[fid]:reason for fid,reason in report["failed_frames"].items()
                                   if fid in mapping}
        CaptureProgress(root,effective,set(pinned),report).publish(force=True)
        return info


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--preview",action="store_true")
    args = parser.parse_args()
    print(json.dumps(activate(args.root.resolve(),args.preview),indent=2))


if __name__ == "__main__":
    main()
