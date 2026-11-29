"""Shared native frame format and verification."""
import json

from benchmark.camera_fixture import VERSION
from training.decorative_labels import properties_for

FILES = ("rgb.png", "camera.json", "world-readback.json", "labels.json", "labels.npz")

CAMERA_FIELDS = ("eye_world", "yaw_pitch_deg", "vertical_fov_deg", "view_rotation_projection", "image_size")

def read(path):
    return json.loads(path.read_bytes())

def check_scene(view, pose, rows, expected):
    if (pose["minecraft_version"] != VERSION or pose["id"] != view["id"] or pose["raining"]
            or pose["thundering"] or pose["clock_ticks"] % 24000 != view["clock_ticks"]
            or pose["clouds"] not in ("false", "off")
            or pose["resource_packs"] != ["vanilla"] or not pose["hud_hidden"]):
        raise ValueError(f"Unexpected native conditions for {view['id']}: {pose}")
    if "client_skylight_checked_cells" in pose and pose["client_skylight_checked_cells"] != len(rows):
        raise ValueError(f"Incomplete native client skylight readback in {view['id']}")
    states = {(r["x"], r["y"], r["z"]): r for r in rows}
    if len(states) != len(rows) or states.keys() != expected.keys():
        raise ValueError(f"Missing or duplicated server readbacks in {view['id']}")
    for point, entry in expected.items():
        actual = states[point]
        if actual["block_id"] != entry["block_id"]:
            raise ValueError(f"Incorrect block {view['id']} {point}: {actual} != {entry}")
        _, bracket, properties = entry["expected"].partition("[")
        if bracket and properties_for(actual) != dict(p.split("=") for p in properties[:-1].split(",")):
            raise ValueError(f"Incorrect properties {view['id']} {point}: {actual} != {entry}")
    return {p: row for p, row in states.items() if row["block_id"] != "air"}
