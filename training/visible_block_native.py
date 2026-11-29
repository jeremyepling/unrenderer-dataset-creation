"""Stage recipe pages and admit verified native screenshots and first-hit labels."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZipFile

import numpy as np
from PIL import Image

from benchmark.camera_fixture import VERSION
from calibration.world import GROUND, PACK, create_world
from engine.atlas import digest, resource_id
from training.decorative_labels import properties_for, write_labels
from training.framing import measure_framing
from training.front_labels import CAMERA_FIELDS, FILES, check_scene, read
from training.front_layouts import camera
from training.front_structures import member


DATASET = "visible-block-training-v1"
RESOLUTION = (1440, 900)
PROFILE = "java-26.3-vanilla-reconciled-base-texel-resync-v2"


def retry_file_access(operation):
    """Let transient Windows share locks clear before rejecting a complete native frame."""
    for delay in (.05, .15, .35, .75, 1.25):
        try:
            return operation()
        except (FileNotFoundError, PermissionError):
            sleep(delay)
    return operation()


def write(path, value):
    """Keep updated JSON readable during a concurrent status check."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    retry_file_access(lambda: tmp.replace(path))


def page_key(view):
    return view["layout"], view["member"], view["palette"]


def stage(root, layouts, views, batch, metadata, resolution):
    world = root / "fixture/saves/Palette Lab"
    create_world(world, metadata, {"minecraft:random_tick_speed": 0}, DATASET, floor=None)
    (world / "datapacks").mkdir()
    by_page = defaultdict(list)
    for view in views:
        by_page[page_key(view)].append(view)
    ids = {key: number for number, key in enumerate(dict.fromkeys(map(page_key, batch)), 1)}
    recorded, blocks, pages = [], [], {}
    with ZipFile(world / "datapacks" / PACK, "w") as pack:
        fmt = [metadata["pack_version"][f"data_{part}"] for part in ("major", "minor")]
        member(pack, "pack.mcmeta", json.dumps(dict(pack=dict(description=DATASET, min_format=fmt, max_format=fmt))))
        for (layout_id, variant, palette), group in by_page.items():
            page = ids[layout_id, variant, palette]
            recipe = layouts[layout_id]
            cells = recipe.scene(variant, palette)
            match = cells.keys() | recipe.scene(1 - variant, palette).keys()
            relative = np.array(sorted(match))
            offset = np.array([384 * page, 145, 16])
            envelope = relative + offset
            origin = envelope.min(0).tolist()
            dimensions = (np.ptp(envelope, axis=0) + 1).tolist()
            entries, commands = {}, []
            for point, state in sorted(cells.items()):
                x, y, z = xyz = tuple(int(c + d) for c, d in zip(point, offset))
                state = resource_id(state)
                commands.append(f"setblock {x} {y} {z} {state} strict")
                row = dict(page=page, x=x, y=y, z=z, block_id=state.partition("[")[0].removeprefix("minecraft:"), expected=state)
                entries[xyz] = row
                blocks.append(row)
            pages[page] = entries
            member(pack, f"data/palette_lab/function/page_{page}.mcfunction", "\n".join(commands) + "\n")
            for view in group:
                # The frozen page number preserves camera coordinates on a retry.
                # The matched pair shares the same relative envelope and view.
                pose = camera(envelope, view["angle_deg"], view["elevation_deg"],
                              frame_fraction=.88, aspect=resolution[0] / resolution[1])
                recorded.append(dict(view, **pose, page=page, origin_world=origin, dimensions=dimensions,
                                     cloudless=True, capture_lighting_mode="resync"))
    write(root / "views.json", recorded)
    write(root / "layout.json", dict(version=VERSION, client_sha256=metadata["client_sha256"], blocks=blocks))
    return recorded, pages


def check_camera(view, pose, resolution, occupied_cells):
    yaw, pitch = pose["yaw_pitch_deg"]
    yaw_error = (yaw - (180 - view["angle_deg"]) + 180) % 360 - 180
    if (not np.allclose(pose["eye_world"], [view["x"], view["feetY"] + 1.62, view["z"]], rtol=0, atol=.03)
            or abs(yaw_error) > .05 or abs(pitch - view["elevation_deg"]) > .05
            or abs(pose["vertical_fov_deg"] - 55) > .1 or tuple(pose["image_size"]) != resolution
            or pose.get("mipmap_levels") != 0 or pose.get("terrain_filtering") != "none"
            or pose.get("neighbor_shapes_reconciled") is not True
            or pose.get("settle_policy", "fixed") != view.get("settle_policy", "fixed")
            or pose.get("capture_lighting_mode") != "resync"
            or pose.get("client_skylight_checked_cells") != occupied_cells):
        raise ValueError(f"Native camera or client light readback disagrees for {view['id']}")


def is_historical_dusk_replacement(root, frame):
    from training.visible_block_dusk_replacement import ARCHIVE

    fid = frame["id"]
    if frame["lighting"] != "afternoon" or not fid.endswith("-afternoon"):
        return False
    mapping = root / ARCHIVE / "id-mapping.json"
    return mapping.is_file() and read(mapping).get(fid.removesuffix("-afternoon") + "-dusk") == fid


def replacement_skylight_corrections(reference, candidate):
    """Allow a stale historical zero beside the build to become open-sky 15."""
    if len(reference) != len(candidate):
        raise ValueError("Server readback length changed")
    key = "south_sky_light"
    columns = {}
    for row in candidate:
        if resource_id(row["block_id"]) != "minecraft:air":
            column = (row["x"], row["z"])
            columns[column] = max(columns.get(column, row["y"]), row["y"])
    corrections = []
    for before, after in zip(reference, candidate):
        if before == after:
            continue
        x, y, z = (after[axis] for axis in ("x", "y", "z"))
        obstruction = columns.get((x, z + 1))
        if (before.get(key) != 0 or after.get(key) != 15
                or dict(before, south_sky_light=15) != after
                or (obstruction is not None and obstruction >= y)):
            raise ValueError(f"Readback changed beyond verified open-sky correction at {(x, y, z)}")
        corrections.append(dict(xyz=[x, y, z], south_xyz=[x, y, z + 1], before=0, after=15))
    return corrections


def verify_historical_skylight(root, view, parent, rows, corrections):
    from training.visible_block_dusk_replacement import ARCHIVE

    archive = root / ARCHIVE
    old_id = view["id"].removesuffix("-afternoon") + "-dusk"
    old_readback = archive / "recovery" / old_id / "world-readback.json"
    if old_readback.is_file():
        if replacement_skylight_corrections(read(old_readback), rows) != corrections:
            raise ValueError(f"Historical readbacks disagree on the skylight correction: {view['id']}")
        return

    old = read(archive / "dusk-receipts.json")[old_id]["frame"]
    previous = read(archive / "verified-replacements.json")["per_id"][old_id]
    if (previous["new_id"] != view["id"]
            or previous["verified_open_sky_corrections"] != corrections
            or (corrections and old["files"]["world-readback.json"] != digest(parent / "world-readback.json"))):
        raise ValueError(f"Archived receipt does not prove this skylight correction: {view['id']}")


def verify_parent(view, pose, parent, rows, root):
    from training.visible_block_dusk_replacement import ARCHIVE

    original = read(parent / "camera.json")
    origin = np.array(view["origin_world"])
    parent_record = read(parent / "frame.json")
    parent_origin = np.array(parent_record["origin_world"])
    offset = origin - parent_origin
    # Stable page numbers keep capture world coordinates and random model variants fixed
    # across retries. A different pose or readback must never reuse the noon target.
    if np.any(offset) or any(original[key] != pose[key] for key in CAMERA_FIELDS):
        raise ValueError(f"Camera changed across lighting pair: {view['id']}")
    parent_rows = read(parent / "world-readback.json")
    corrections = []
    if rows != parent_rows:
        if parent_record["lighting"] != "noon" or not is_historical_dusk_replacement(root, view):
            raise ValueError(f"Server state or lighting geometry changed across pair: {view['id']}")
        corrections = replacement_skylight_corrections(parent_rows, rows)
        verify_historical_skylight(root, view, parent, rows, corrections)
    elif ((root / ARCHIVE / "verified-replacements.json").is_file()
          and is_historical_dusk_replacement(root, view)):
        verify_historical_skylight(root, view, parent, rows, corrections)
    return parent_record, corrections


def verify_effective_scene(view, pose, rows, expected):
    authored = []
    for row in rows:
        if "authored_state" not in row:
            authored.append(row)
            continue
        original = dict(row, state=row["authored_state"])
        authored.append(original)
        actual, prior = properties_for(row), properties_for(original)
        changed = {key for key in actual.keys() | prior.keys() if actual.get(key) != prior.get(key)}
        block_id = row["block_id"]
        if block_id.endswith("_stairs"):
            allowed = {"shape"}
        elif block_id.endswith("_fence"):
            allowed = {"east", "north", "south", "west"}
        elif block_id.endswith("_fence_gate"):
            allowed = {"in_wall"}
        else:
            allowed = set()
        if not changed or not changed <= allowed:
            raise ValueError(f"Unexpected neighbor shape change in {view['id']}: {row}")
    check_scene(view, pose, authored, expected)
    return {(row["x"], row["y"], row["z"]): row for row in rows}


def finalize(root, attempt, view, expected, jar, resolution, client_sha256):
    fid = view["id"]
    capture = attempt / "captures"
    pose = read(capture / f"{fid}.json")
    rows = read(capture / f"{fid}-blocks.json")
    states = verify_effective_scene(view, pose, rows, expected)
    check_camera(view, pose, resolution, len(states))
    frames = root / "frames"
    parent = frames / view["parent_id"]
    with TemporaryDirectory(dir=frames) as temp:
        frame = Path(temp) / fid
        frame.mkdir()
        for extension, name in ((".png", "rgb.png"), (".json", "camera.json"), ("-blocks.json", "world-readback.json")):
            shutil.copyfile(capture / f"{fid}{extension}", frame / name)
        with Image.open(frame / "rgb.png") as native:
            if native.format != "PNG" or native.size != resolution:
                raise ValueError(f"Native PNG does not match camera: {fid}")
            rgb = np.asarray(native.convert("RGB"))
        corrections = []
        if fid == view["parent_id"]:
            counts = write_labels(pose, states, view["origin_world"], frame, jar=jar, cutouts=True)
            reference = view["lighting"]
        else:
            parent_record, corrections = verify_parent(view, pose, parent, rows, root)
            counts = parent_record["counts"]
            reference = parent_record["lighting"]
            labels = read(parent / "labels.json")
            labels["frame_id"] = fid
            write(frame / "labels.json", labels)
            shutil.copyfile(parent / "labels.npz", frame / "labels.npz")
        counts = {key: value for key, value in counts.items() if key.startswith("visible_")}
        with np.load(frame / "labels.npz", allow_pickle=False) as arrays:
            owners = arrays["face_id"]
        framing = measure_framing(pose, rows, GROUND, owners)
        if not framing["accepted"]:
            raise ValueError(f"Whole structure framing failed: {fid} {framing}")
        lighting_delta = None
        if fid != view["parent_id"]:
            mask = owners > 0
            with Image.open(parent / "rgb.png") as native:
                reference_rgb = np.asarray(native.convert("RGB"))
            lighting_delta = float(np.abs(rgb[mask].astype(np.int16) - reference_rgb[mask]).mean())
            if lighting_delta < 1.0:
                raise ValueError(f"Visible RGB did not materially change from {reference} for {fid}: {lighting_delta:.3f}")
        info = dict(view, dataset=DATASET, version=VERSION, client_sha256=client_sha256, profile=PROFILE,
                    directory=f"frames/{fid}", ground_y=GROUND, floor="void", counts=counts, framing=framing,
                    neighbor_shape_changes=sum("authored_state" in row for row in rows),
                    native_attempt=attempt.relative_to(root).as_posix(),
                    files={name: digest(frame / name) for name in FILES})
        if reference == "noon":
            info["mean_abs_visible_rgb_change_from_noon"] = lighting_delta
        elif lighting_delta is not None:
            info.update(lighting_reference=reference,mean_abs_visible_rgb_change_from_reference=lighting_delta)
        if corrections:
            info["replacement_skylight_corrections"] = corrections
        write(frame / "frame.json", info)
        frame.rename(frames / fid)
    return info
