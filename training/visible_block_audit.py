"""Independently check admitted visible-block frames and summarize their coverage."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from benchmark.camera_labels import screen_matrix
from engine.atlas import digest, resource_id
from training.framing import measure_framing
from training.front_labels import CAMERA_FIELDS, FILES, read
from training.visible_block_native import check_camera, is_historical_dusk_replacement, replacement_skylight_corrections


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_depth_geometry(pose, faces, owner, depth):
    projection = screen_matrix(pose)
    projection /= np.linalg.norm(projection[2, :3])
    eye = np.asarray(pose["eye_world"])
    corners = np.asarray([face["corners_world"] for face in faces])
    normals = np.asarray([face["normal_world"] for face in faces])
    projected = (corners - eye) @ projection[:, :3].T + projection[:, 3]
    expected_corners = projected[..., :2] / projected[..., 2:]
    require(np.allclose(expected_corners, [face["corners_px"] for face in faces], rtol=0, atol=.0001),
            "face corners disagree with the native camera matrix")
    painted = np.flatnonzero(owner)
    sampled = painted[np.linspace(0, len(painted) - 1, min(257, len(painted)), dtype=int)]
    rows, cols = np.unravel_index(sampled, owner.shape)
    indices = owner[rows, cols] - 1
    rays = np.column_stack((cols + .5, rows + .5, np.ones(len(rows))))
    homogeneous = rays * depth[rows, cols, None] - projection[:, 3]
    points = homogeneous @ np.linalg.inv(projection[:, :3]).T + eye
    errors = np.sum((points - corners[indices, 0]) * normals[indices], axis=1)
    require(np.all(np.abs(errors) < .0001), "native owner/depth samples miss their named face plane")


def check_frame(folder, frame):
    require(frame["id"] == folder.name, "frame ID differs from directory")
    require(set(frame["files"]) == set(FILES), "incomplete file digest inventory")
    for name, expected in frame["files"].items():
        require(digest(folder / name) == expected, f"{name} digest differs")

    pose = read(folder / "camera.json")
    world = read(folder / "world-readback.json")
    target = read(folder / "labels.json")
    require(target["frame_id"] == pose["id"] == frame["id"], "label or camera frame differs")
    require(pose["minecraft_version"] == "26.3", "unexpected capture version")
    require(pose.get("neighbor_shapes_reconciled"), "native capture did not reconcile neighbor shapes")
    require(pose.get("mipmap_levels") == 0 and pose.get("terrain_filtering") == "none",
            "native cutouts were not rendered with the intended texture profile")
    require(pose["clock_ticks"] % 24000 == frame["clock_ticks"], "unexpected capture clock")
    with Image.open(folder / "rgb.png") as image:
        require(image.format == "PNG" and list(image.size) == pose["image_size"],
                "RGB lacks native camera dimensions")
        image.verify()
    with np.load(folder / "labels.npz", allow_pickle=False) as raster:
        owner, depth = raster["face_id"], raster["depth_z"]
    require(owner.dtype == np.uint16 and depth.dtype == np.float32 and owner.shape == depth.shape,
            "unexpected face/depth array shape or dtype")
    visible = owner > 0
    require(np.all(np.isfinite(depth[visible]) & (depth[visible] > 0)), "invalid visible depth")
    require(np.isnan(depth[~visible]).all(), "unlabeled pixel has depth")
    framing = measure_framing(pose, world, frame["ground_y"], owner)
    require(framing["accepted"], "whole build fails the 2% framing rule")

    world_points = {(b["x"], b["y"], b["z"]): b for b in world}
    require(len(world_points) == len(world), "duplicate server position")
    blocks, counts = {}, np.bincount(owner.ravel())
    for block in target["blocks"]:
        point = tuple(block["xyz_world"])
        actual = world_points.get(point)
        require(actual is not None and resource_id(actual["block_id"]) == block["block_id"]
                and actual["state"] == block["state"], f"label differs from server at {point}")
        require(tuple(block["xyz_local"]) == tuple(a - b for a, b in zip(point, frame["origin_world"])),
                f"world and local positions disagree at {point}")
        blocks[block["id"]] = point
    require(len(blocks) == len(target["blocks"]) == len(set(blocks.values())),
            "duplicate visible block index or position")
    require(len(counts) == len(target["faces"]) + 1 and len(counts) > 1,
            "face table and raster ID ranges disagree")
    covered = set()
    for index, face in enumerate(target["faces"], 1):
        require(face["id"] == index and counts[index] == face["visible_pixels"] and counts[index] > 0,
                f"inconsistent raster count for face {index}")
        require(tuple(face["xyz_world"]) == blocks[face["block"]], f"invalid owner for face {index}")
        require(np.isfinite(face["corners_px"]).all(), f"invalid projected corners for face {index}")
        covered.add(face["block"])
    require(covered == blocks.keys(), "visible block table contains an unseen block")
    check_depth_geometry(pose, target["faces"], owner, depth)
    if frame["parent_id"] != frame["id"]:
        check_lighting(folder, frame, pose, owner)
    return framing, Counter(block["geometry_kind"] for block in target["blocks"]), world, pose


def check_lighting(folder, frame, pose, owner):
    parent = folder.parent / frame["parent_id"]
    parent_frame = read(parent / "frame.json")
    parent_pose = read(parent / "camera.json")
    require(parent_frame["parent_id"] == parent_frame["id"] and parent_frame["lighting"] != frame["lighting"],
            "lighting pair has incorrect parent")
    require(all(pose[key] == parent_pose[key] for key in CAMERA_FIELDS), "camera changes with lighting")
    require(frame["files"]["labels.npz"] == parent_frame["files"]["labels.npz"],
            "ownership or depth changes with lighting")
    world = read(folder / "world-readback.json")
    reference_world = read(parent / "world-readback.json")
    corrections = frame.get("replacement_skylight_corrections", [])
    if corrections:
        require(parent_frame["lighting"] == "noon" and is_historical_dusk_replacement(folder.parent.parent, frame),
                "skylight correction is outside the historical afternoon replacement")
        require(replacement_skylight_corrections(reference_world, world) == corrections,
                "claimed skylight changes differ from native readback")
    else:
        require(world == reference_world, "server readback changes with lighting")
    with Image.open(folder / "rgb.png") as rgb, Image.open(parent / "rgb.png") as reference:
        difference = np.asarray(rgb.convert("RGB"), dtype=np.int16) - np.asarray(reference.convert("RGB"))
    change = float(np.abs(difference[owner > 0]).mean())
    if parent_frame["lighting"] == "noon":
        recorded = frame["mean_abs_visible_rgb_change_from_noon"]
    else:
        require(frame["lighting_reference"] == parent_frame["lighting"], "incorrect measured lighting reference")
        recorded = frame["mean_abs_visible_rgb_change_from_reference"]
    require(change >= 1 and np.isclose(change, recorded),
            "visible pixels do not show the reported real lighting change")


def audit(root, *, frame_ids=None, include_components=False, plan=None):
    failed, splits, kinds, states, block_ids = {}, Counter(), Counter(), Counter(), Counter()
    layouts, families, light_changes = defaultdict(set), defaultdict(set), []
    decorated, matched_poses = Counter(), {}
    min_visible_fraction = 1.
    reconciled_shape_changes = 0
    bytes_verified = 0
    plan_file = root / "plan.json"
    plan = plan if plan is not None else read(plan_file)
    planned = {row["id"]: row for batch in plan["batches"] for row in batch}
    require(len(planned) == sum(map(len, plan["batches"])) == plan["frame_count"],
            "frozen plan contains duplicates or has incorrect expected count")
    if frame_ids is None:
        markers = sorted((root / "frames").glob("*/frame.json"))
    else:
        markers = [root / "frames" / fid / "frame.json" for fid in sorted(frame_ids)
                   if (root / "frames" / fid / "frame.json").is_file()]
    rods = {"server_frames": [], "visible_frames": []}
    for marker in markers:
        try:
            frame = read(marker)
            recipe = planned[marker.parent.name]
            require(all(frame[key] == value for key, value in recipe.items()), "admitted frame differs from frozen plan")
            require(frame["client_sha256"] == plan["client_sha256"], "admitted client differs from frozen plan")
            require(frame["profile"] == plan["profile"], "admitted render profile differs from frozen plan")
            framing, visible_kinds, world, pose = check_frame(marker.parent, frame)
            require(framing["image_size"] == plan["resolution"], "admitted resolution differs from frozen plan")
            if include_components:
                check_camera(frame, pose, tuple(plan["resolution"]), len(world))
            pair_key = (frame["layout"], frame["palette"], frame["angle"], frame["lighting"])
            relative_eye = np.asarray(pose["eye_world"]) - frame["origin_world"]
            match_values = np.r_[relative_eye, pose["yaw_pitch_deg"], pose["vertical_fov_deg"]]
            if pair_key in matched_poses:
                require(np.allclose(match_values, matched_poses[pair_key], rtol=0, atol=.03),
                        "camera changes across a matched geometry pair")
            else:
                matched_poses[pair_key] = match_values
            splits[frame["split"]] += 1
            layouts[frame["layout"]].add(frame["split"])
            families[frame["family"]].add(frame["split"])
            kinds.update(visible_kinds)
            states.update(row["state"] for row in world)
            block_ids.update(resource_id(row["block_id"]) for row in world)
            if any(resource_id(row["block_id"]) == "minecraft:lightning_rod" for row in world):
                rods["server_frames"].append(frame["id"])
            if visible_kinds["lightning_rod"]:
                rods["visible_frames"].append(frame["id"])
            reconciled_shape_changes += sum("authored_state" in row for row in world)
            if frame["pair_kind"] == "decorated-decorated" or (
                    frame["pair_kind"] == "cube-decorated" and frame["member"] == 1):
                decorated[frame["split"]] += 1
            width, height = framing["image_size"]
            for margins in (framing["visible_margins_px"], framing["projected_margins_px"]):
                min_visible_fraction = min(min_visible_fraction, *(v / d for v, d in zip(margins, (width, height) * 2)))
            lighting_delta = frame.get("mean_abs_visible_rgb_change_from_reference",
                                       frame.get("mean_abs_visible_rgb_change_from_noon"))
            if lighting_delta is not None:
                light_changes.append(lighting_delta)
            bytes_verified += sum((marker.parent / name).stat().st_size for name in (*FILES, marker.name))
        except (ValueError, OSError, KeyError, TypeError) as error:
            failed[marker.parent.name] = str(error)
    result = {
        "dataset": root.name,
        "plan_sha256": digest(plan_file),
        "expected_frames": len(planned),
        "frames_checked": len(markers),
        "valid_frames": splits.total(),
        "by_split": dict(splits),
        "decorated_frames_by_split": dict(decorated),
        "layouts": len(layouts),
        "families": len(families),
        "layouts_in_multiple_splits": sorted(key for key, values in layouts.items() if len(values) > 1),
        "families_in_multiple_splits": sorted(key for key, values in families.items() if len(values) > 1),
        "visible_geometry_observations": dict(kinds),
        "server_state_observations": dict(sorted(states.items())),
        "server_block_id_observations": dict(sorted(block_ids.items())),
        "neighbor_shape_change_observations": reconciled_shape_changes,
        "smallest_edge_clearance_fraction": min_visible_fraction if splits else None,
        "lighting_pairs": len(light_changes),
        "smallest_mean_visible_lighting_change": min(light_changes, default=None),
        "verified_bytes": bytes_verified,
        "failed": failed,
        "missing_receipts": len(set(planned) - {marker.parent.name for marker in markers}),
    }
    if include_components:
        result["components"] = {
            "layout_splits": {key: sorted(values) for key, values in layouts.items()},
            "family_splits": {key: sorted(values) for key, values in families.items()},
            "matched_poses": [(key, values.tolist()) for key, values in matched_poses.items()],
            "lightning_rod_cases": rods,
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to audit.json under the dataset root")
    parser.add_argument("--expected", type=int, help="Expected valid frame count. Default is the frozen plan count.")
    parser.add_argument("--allow-partial", action="store_true", help="Check captured receipts while a dataset is incomplete")
    args = parser.parse_args(argv)
    report = audit(args.dataset)
    output = args.output or args.dataset / "audit.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['valid_frames']}/{report['frames_checked']} native frames verified. {output}")
    invalid = report["failed"] or report["layouts_in_multiple_splits"] or report["families_in_multiple_splits"]
    expected = args.expected if args.expected is not None else report["expected_frames"]
    return int(bool(invalid) or not report["valid_frames"]
               or (not args.allow_partial and report["valid_frames"] != expected))


if __name__ == "__main__":
    raise SystemExit(main())
