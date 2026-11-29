"""Audit the planned visible-block v1 cohort without opening Minecraft."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path

from training.visible_block_recipes import EXPECTED_FRAMES, PALETTES, SHAPE_TYPES, iter_layouts


def appearance_ties(atlas, jar=None):
    """Find same-sprite face ambiguity among the chosen palette and decoration IDs."""
    from io import BytesIO
    from zipfile import ZipFile

    from PIL import Image

    from engine.atlas import digest, discover

    chosen = {f"minecraft:{row[role]}" for row in PALETTES for role in ("wall", "trim", "accent")}
    chosen.update(f"minecraft:{row['wood']}_{shape}" for row in PALETTES
                  for shape in ("log", "door", "trapdoor", "fence_gate", "fence", "stairs", "slab"))
    manifest = json.loads(atlas.read_bytes())
    jar = jar or discover("26.3")
    client_hash = digest(jar)
    if manifest["version"] != "26.3" or manifest["recipe"]["client_sha256"] != client_hash:
        raise ValueError("Appearance atlas and capture client use different Java 26.3 assets")
    identities = defaultdict(list)
    with ZipFile(jar) as assets:
        for tile in manifest["textures"]:
            matches = sorted(chosen.intersection(tile["face_blocks"]))
            if matches:
                with Image.open(BytesIO(assets.read(tile["source"]))) as tile_image:
                    sprite = tile_image.convert("RGBA")
                    key = sprite.size, sha256(sprite.tobytes()).hexdigest()
                identities[key].append(dict(sprite=tile["id"], face_blocks=matches))
    ties = []
    for (size, texture_digest), tiles in identities.items():
        blocks = sorted({block for tile in tiles for block in tile["face_blocks"]})
        if len(blocks) > 1:
            ties.append(dict(texture_rgba_sha256=texture_digest, size=size, blocks=blocks, sprites=tiles))
    return dict(client="Java 26.3", client_sha256=client_hash, atlas_sha256=digest(atlas),
                compared_palette_block_ids=len(chosen), ties=sorted(ties, key=lambda tie: tie["blocks"]),
                evidence="Identical base sprite RGBA bytes on individual faces, before shading and context.")


def geometry_signature(points):
    """Canonicalize integer XYZ positions under translation, axis permutations and reflections."""
    axes = tuple(zip(*points))
    mins = tuple(min(axis) for axis in axes)
    sizes = tuple(max(axis) - low for axis, low in zip(axes, mins))
    local = tuple(tuple(value - low for value, low in zip(point, mins)) for point in points)
    ordered = sorted(sizes)
    signatures = []
    for permutation in permutations(range(3)):
        if [sizes[axis] for axis in permutation] != ordered:
            continue
        transformed = tuple(tuple(point[axis] for axis in permutation) for point in local)
        for flip_x, flip_y, flip_z in product((False, True), repeat=3):
            orientation = sorted((
                ordered[0] - x if flip_x else x,
                ordered[1] - y if flip_y else y,
                ordered[2] - z if flip_z else z,
            ) for x, y, z in transformed)
            signatures.append(orientation)
    canonical = min(signatures)
    payload = bytes(value for point in canonical for value in point)
    return sha256(payload).hexdigest()


def block_id(state):
    return state.split("[", 1)[0]


def shape_type(state):
    block = block_id(state)
    return next((kind for kind in SHAPE_TYPES if block == kind or block.endswith("_" + kind)), "full_cube")


def compare_pair(first, second):
    shared = first.keys() & second.keys()
    return dict(
        occupied_a=len(first),
        occupied_b=len(second),
        shared_positions=len(shared),
        same_block_ids=sum(block_id(first[p]) == block_id(second[p]) for p in shared),
        same_states=sum(first[p] == second[p] for p in shared),
        position_jaccard=round(len(shared) / len(first.keys() | second.keys()), 6),
        changed_properties=state_changes(first, second, shared),
    )


def state_changes(first, second, shared):
    def by_property(state):
        _, sep, values = state.partition("[")
        return dict(part.split("=", 1) for part in values.rstrip("]").split(",")) if sep else {}

    changed = Counter()
    for p in shared:
        if first[p] == second[p] or block_id(first[p]) != block_id(second[p]):
            continue
        a, b = by_property(first[p]), by_property(second[p])
        for key in a.keys() | b.keys():
            if a.get(key) != b.get(key):
                changed[f"{shape_type(first[p])}.{key}"] += 1
    return dict(sorted(changed.items()))


def audit_recipes(layouts=None):
    """Count planned states once per palette and member, before multiplying by viewpoints."""
    layouts = iter_layouts() if layouts is None else layouts
    by_split, by_light, by_palette, by_angle, by_archetype = (Counter() for _ in range(5))
    states, shapes, properties = Counter(), Counter(), Counter()
    pair_kinds, pair_summary, layout_sizes = Counter(), defaultdict(Counter), {}
    family_splits, by_geometry, duplicates = defaultdict(set), {}, []
    frame_ids, pairs = set(), []
    mixed_in_range = mixed_heavy = 0
    for layout in layouts:
        family_splits[layout.family].add(layout.split)
        pair_kinds[layout.pair_kind] += 1
        properties[layout.pair_property] += 1
        for row in layout.frames():
            if row["id"] in frame_ids:
                raise ValueError(f"Duplicate scheduled frame {row['id']}")
            frame_ids.add(row["id"])
            by_split[row["split"]] += 1
            by_light[row["lighting"]] += 1
            by_palette[row["palette_id"]] += 1
            by_angle[row["angle"]] += 1
            by_archetype[row["archetype"]] += 1
        signatures = set()
        for palette in range(2):
            scenes = [layout.scene(member, palette) for member in range(2)]
            for scene in scenes:
                states.update(scene.values())
                shapes.update(shape_type(state) for state in scene.values())
                if palette == 0:
                    signatures.add(geometry_signature(scene))
            if palette == 0:
                outcome = compare_pair(*scenes)
                layout_sizes[layout.id] = sorted(max(axis) - min(axis) + 1 for axis in zip(*scenes[0]))
        for signature in sorted(signatures):
            prior_layout, prior_split = by_geometry.setdefault(signature, (layout.id, layout.split))
            if prior_layout != layout.id:
                duplicates.append(dict(layout=layout.id, split=layout.split, other_layout=prior_layout,
                                       other_split=prior_split, signature=signature))
        decorated = sum(shape_type(state) != "full_cube" for state in scenes[1].values())
        decorated_fraction = decorated / len(scenes[1])
        if layout.pair_kind == "cube-decorated":
            mixed_in_range += 0.05 <= decorated_fraction <= 0.25
            mixed_heavy += decorated_fraction > 0.25
        summary = pair_summary[layout.pair_kind]
        summary["occupancy_ties"] += outcome["position_jaccard"] == 1
        summary["near_ties_ge_90_pct_positions"] += outcome["position_jaccard"] >= 0.9
        summary["state_ties"] += outcome["occupied_a"] == outcome["occupied_b"] == outcome["same_states"]
        pairs.append(dict(layout=layout.id, family=layout.family, split=layout.split,
                          archetype=layout.archetype, pair_kind=layout.pair_kind,
                          pair_property=layout.pair_property, decorated_fraction=round(decorated_fraction, 6),
                          dimensions_sorted=layout_sizes[layout.id], **outcome))

    return dict(
        frames=len(frame_ids), layouts=len(pairs), families=len(family_splits), by_split=dict(by_split),
        frames_by_light=dict(by_light), frames_by_palette=dict(by_palette),
        frames_by_angle=dict(by_angle), frames_by_archetype=dict(by_archetype),
        layout_pairs_by_kind=dict(pair_kinds), pair_properties=dict(properties),
        pair_ties={kind: dict(ties) for kind, ties in pair_summary.items()},
        intended_geometry_counts=dict(sorted(shapes.items())), intended_state_counts=dict(sorted(states.items())),
        mixed_pairs_with_5_to_25_pct_decoration=mixed_in_range,
        mixed_pairs_with_over_25_pct_decoration=mixed_heavy,
        geometry_signatures=len(by_geometry), geometry_duplicates=duplicates,
        geometry_duplicates_across_splits=[row for row in duplicates if row["split"] != row["other_split"]],
        families_in_multiple_splits=sorted(name for name, splits in family_splits.items() if len(splits) > 1),
        pairs=pairs,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atlas", type=Path, help="Optional prepared atlas.json for exact face sprite tie audit")
    parser.add_argument("--jar", type=Path, help="Minecraft Java 26.3 client JAR for the optional atlas audit")
    args = parser.parse_args(argv)
    report = audit_recipes()
    if args.atlas:
        report["appearance"] = appearance_ties(args.atlas, args.jar)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['frames']} planned frames, {report['layouts']} layouts, "
          f"{report['geometry_signatures']} unique position sets, "
          f"{len(report['geometry_duplicates'])} duplicate position sets across layouts")
    return int(report["frames"] != EXPECTED_FRAMES or bool(report["geometry_duplicates"])
               or bool(report["families_in_multiple_splits"]))


if __name__ == "__main__":
    raise SystemExit(main())
