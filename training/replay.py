"""Recapture selected daytime views from a verified local dataset."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from engine.atlas import digest, discover
from training.front_labels import FILES, read
from training.visible_block_capture import CaptureProgress, recipe_layouts, run_batch, writer_lock
from training.visible_block_native import write


def verify(reference, root, ids):
    results = {}
    for frame_id in sorted(ids):
        old, new = (directory / "frames" / frame_id for directory in (reference, root))
        matches = {}
        original_files = read(old / "frame.json")["files"]
        new_files = read(new / "frame.json")["files"]
        for name in FILES:
            old_sha, new_sha = digest(old / name), digest(new / name)
            if old_sha != original_files[name] or new_sha != new_files[name]:
                raise ValueError(f"Frame payload differs from its receipt: {frame_id}/{name}")
            matches[name] = old_sha == new_sha
        world = "world-readback.json"
        results[frame_id] = dict(byte_matches=matches,
                                 world_rows_match=read(old / world) == read(new / world))
    passed = all(row["world_rows_match"] and all(
        match for name, match in row["byte_matches"].items() if name != "world-readback.json")
        for row in results.values())
    write(root / "replay.json", dict(reference_plan_sha256=digest(reference / "plan.json"),
                                     frames=results, passed=passed))
    print(json.dumps(results, indent=2))
    return int(not passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id", action="append", required=True)
    parser.add_argument("--verify-only", action="store_true", help="Compare an existing replay without starting Minecraft")
    for name in ("jar", "minecraft-dir", "gradle-home", "manifest", "java-home"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    reference, root = args.reference.resolve(), args.out.resolve()
    if root == reference or reference in root.parents:
        parser.error("Choose a fresh output directory outside the reference dataset")
    plan = read(reference / "plan.json")
    ids = set(args.id)
    selected = defaultdict(list)
    for number, batch in enumerate(plan["batches"], 1):
        for view in batch:
            if view["id"] in ids:
                if view["lighting"] not in {"morning", "afternoon"} or view["parent_id"] not in ids:
                    parser.error("Select daytime views and include each view's morning reference")
                selected[number].append(view)
    if sum(map(len, selected.values())) != len(args.id):
        parser.error("Every selected frame must appear exactly once in the reference plan")
    if args.verify_only:
        return verify(reference, root, ids)
    args.jar = (args.jar or discover(plan["version"])).resolve()
    if digest(args.jar) != plan["client_sha256"]:
        raise ValueError("Replay requires the reference plan's exact vanilla client JAR")
    layouts = recipe_layouts()
    args.keep_client = False
    root.mkdir(parents=True)
    with writer_lock(root):
        (root / "frames").mkdir()
        (root / "batches").mkdir()
        replay = dict(plan, frame_count=len(ids), layout_count=len({
            view["layout"] for views in selected.values() for view in views}),
            batches=list(selected.values()))
        write(root / "plan.json", replay)
        progress = CaptureProgress(root, replay, set(), {})
        for number, views in selected.items():
            for _ in range(2):
                run_batch(root, number, views, layouts, progress, replay, args,
                          original_batch=plan["batches"][number - 1])
                if all(view["id"] in progress.complete for view in views):
                    break
        if progress.complete != ids:
            raise RuntimeError(f"Replay did not capture {sorted(ids - progress.complete)}")
        return verify(reference, root, ids)


if __name__ == "__main__":
    raise SystemExit(main())
