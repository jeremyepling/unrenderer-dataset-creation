"""Capture a native, resumable curation pilot before admitting a new training corpus.

RGB, camera and live block states are preserved. These are human review candidates,
not training admissions: visibility labels and train/test splits are deliberately
deferred until the build recipe has been reviewed.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import count
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

from PIL import Image, ImageDraw
import numpy as np

from calibration.world import PACK, create_world
from engine.atlas import digest, discover
from training.decorative_labels import properties_for
from training.front_structures import member
from training.front_layouts import camera as fit_exterior_camera
from training.visible_block_capture import writer_lock
from training.visible_block_recipes import CLOCK as REFERENCE_CLOCK

REPO = Path(__file__).resolve().parents[1]
DATASET = 'realistic-build-review-v1'
TIERS = ('Full blocks', 'Structural details', 'Decorative details')
RESOLUTION = (1440, 900)
CLOCK = {'morning': 400, 'afternoon': 11400}
PILOT_VALIDATION = {
    'quartz-modern-villa', 'brick-freight-warehouse', 'sandstone-courtyard-home', 'spruce-stables',
    'spruce-library', 'quartz-modern-loft',
}
PILOT_TRAIN = {
    'oak-field-cottage', 'pine-forest-cabin', 'medieval-market-shop', 'deepslate-blacksmith',
    'oak-grain-barn', 'timber-glass-greenhouse-v2', 'stone-watermill', 'brick-row-houses',
    'ridge-watchtower', 'mangrove-raised-house', 'farmhouse-kitchen', 'brick-hearth-living-room',
    'inn-dining-hall', 'deep-enchanting-room', 'oak-cool-pantry', 'cherry-tea-room',
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read(path):
    return json.loads(path.read_bytes())


def pose_from_camera(camera, offset):
    if camera['fov'] != 55:
        raise ValueError('The native capture profile requires vertical FOV 55')
    yaw, pitch = map(math.radians, (camera['yaw'], camera['pitch']))
    x, feet_y, z = (camera[k] + offset[i] for i, k in enumerate(('x', 'feetY', 'z')))
    target = [x - 10 * math.sin(yaw) * math.cos(pitch),
              feet_y + 1.62 - 10 * math.sin(pitch), z + 10 * math.cos(yaw) * math.cos(pitch)]
    return dict(x=x, feetY=feet_y, z=z, target=target)


def pilot_cameras(scene):
    base = scene.camera(0)
    cameras = {'review': base}
    if scene.kind == 'interior':
        # Use the same known-clear eye inside the room and pan to each side.
        cameras.update({f'pan-{side}': dict(base, yaw=base['yaw'] + delta)
                        for side, delta in (('left', -12), ('right', 12))})
    else:
        occupied = {p for tier in range(3) for p in scene.scene(tier) if p[1] > 0}
        opposite = 38 if base['yaw'] > 0 else -38
        for side, azimuth in (('front', 0), ('opposite', opposite)):
            pose = fit_exterior_camera(occupied, 180 + azimuth, 20, frame_fraction=.80)
            cameras[f'angle-{side}'] = dict(x=pose['x'], feetY=pose['feetY'], z=pose['z'],
                                          yaw=-azimuth, pitch=20, fov=55)
    return cameras


def new_plan(scenes, jar, lighting, dataset_id=DATASET, title='Realistic Minecraft build review', *, pilot=False):
    rows = []
    for index, scene in enumerate(scenes):
        secondary = 'morning' if index % 2 == 0 else 'afternoon'
        if lighting == 'both':
            lights = tuple(CLOCK)
        elif lighting == 'noon-paired':
            lights = ('noon', secondary)
        else:
            lights = (secondary,)
        cameras = pilot_cameras(scene) if pilot else {None: None}
        for tier in range(3):
            for name, camera in cameras.items():
                for light in lights:
                    variant = f'-{name}' if pilot else ''
                    row = dict(id=f'{scene.id}-t{tier}{variant}-{light}', scene_id=scene.id,
                               title=scene.title, kind=scene.kind, family=scene.family,
                               palette=list(scene.palette), tier=tier, tier_label=TIERS[tier],
                               lighting=light, clock_ticks=REFERENCE_CLOCK[light])
                    if pilot:
                        row.update(camera=camera, angle=name,
                                   split='train' if scene.id in PILOT_TRAIN else 'validation')
                    rows.append(row)
    return dict(dataset_id=dataset_id, title=title, version='26.3',
                purpose='V2 training pilot' if pilot else 'Human recipe curation; not admitted training data', resolution=RESOLUTION,
                created_at=datetime.now(timezone.utc).isoformat(), client_sha256=digest(jar),
                recipe_sha256=digest(REPO / 'training/realistic_build_recipes.py'),
                capture_sha256=digest(Path(__file__)),
                world_generator_sha256=digest(REPO / 'calibration/world.py'), images=rows)


def stage(attempt, rows, scenes, meta, dataset_id=DATASET):
    world = attempt / 'fixture/saves/Palette Lab'
    create_world(world, meta, {'minecraft:random_tick_speed': 0}, dataset_id, floor='grass_block', ground=66)
    (world / 'datapacks').mkdir()
    all_blocks, views, expected = [], [], {}
    # Stable page coordinates depend on the complete scene inventory, not batch selection.
    scene_numbers = {key: index for index, key in enumerate(scenes)}
    with ZipFile(world / 'datapacks' / PACK, 'w') as pack:
        fmt = [meta['pack_version'][f'data_{part}'] for part in ('major', 'minor')]
        member(pack, 'pack.mcmeta', json.dumps(dict(pack=dict(description=dataset_id, min_format=fmt, max_format=fmt))))
        staged_pages = set()
        for row in rows:
            scene = scenes[row['scene_id']]
            page = scene_numbers[scene.id] * 3 + row['tier'] + 1
            # Keep buried foundations (local y=-2) in the same rendered section
            # as the surface; an entirely buried section has no visible mesh.
            offset = (384 * page, 66, 16)
            cells = scene.scene(row['tier'])
            if page not in staged_pages:
                commands, entries = [], {}
                for point, state in sorted(cells.items()):
                    xyz = tuple(int(a + b) for a, b in zip(point, offset))
                    block_id = state.partition('[')[0].removeprefix('minecraft:')
                    entry = dict(page=page, x=xyz[0], y=xyz[1], z=xyz[2], block_id=block_id, expected=state)
                    commands.append(f'setblock {xyz[0]} {xyz[1]} {xyz[2]} {state} strict')
                    entries[xyz] = entry
                    all_blocks.append(entry)
                member(pack, f'data/palette_lab/function/page_{page}.mcfunction', '\n'.join(commands) + '\n')
                expected[page] = entries
                staged_pages.add(page)
            views.append(dict(row, **pose_from_camera(row.get('camera') or scene.camera(row['tier']), offset), page=page,
                              cloudless=True, capture_lighting_mode='resync'))
    write(attempt / 'views.json', views)
    write(attempt / 'layout.json', dict(version='26.3', client_sha256=meta['client_sha256'], blocks=all_blocks))
    return views, expected


def verify_native(view, pose, rows, expected):
    if (pose['id'] != view['id'] or pose['minecraft_version'] != '26.3'
            or pose['clock_ticks'] % 24000 != view['clock_ticks']
            or pose['image_size'] != list(RESOLUTION) or not pose['hud_hidden']
            or pose['resource_packs'] != ['vanilla'] or pose['raining'] or pose['thundering']
            or not pose.get('neighbor_shapes_reconciled') or pose.get('terrain_filtering') != 'none'):
        raise ValueError(f'Native capture conditions disagree: {view["id"]}')
    if not np.allclose(pose['eye_world'], [view['x'], view['feetY'] + 1.62, view['z']], atol=.03, rtol=0):
        raise ValueError('Native eye position disagrees')
    dx, dy, dz = np.asarray(view['target']) - np.asarray(pose['eye_world'])
    yaw, pitch = math.degrees(math.atan2(-dx, dz)), -math.degrees(math.atan2(dy, math.hypot(dx, dz)))
    actual_yaw, actual_pitch = pose['yaw_pitch_deg']
    if (abs((actual_yaw - yaw + 180) % 360 - 180) > .05 or abs(actual_pitch - pitch) > .05
            or abs(pose['vertical_fov_deg'] - 55) > .1):
        raise ValueError('Native camera rotation or field of view disagrees')
    actual = {(r['x'], r['y'], r['z']): r for r in rows}
    if len(actual) != len(rows) or actual.keys() != expected.keys():
        raise ValueError('Native block readback has missing or duplicate cells')
    reconciled = 0
    for point, entry in expected.items():
        row = actual[point]
        if row['block_id'] != entry['block_id']:
            raise ValueError(f'Block changed or disappeared at {point}: {entry["block_id"]} -> {row["block_id"]}')
        authored = dict(row, state=row.get('authored_state', row['state']))
        properties = properties_for(authored)
        suffix = entry['expected'].partition('[')[2]
        wanted = dict(p.split('=') for p in suffix.rstrip(']').split(',')) if suffix else {}
        if any(properties.get(k) != v for k, v in wanted.items()):
            raise ValueError(f'Authored block properties disagree at {point}')
        reconciled += 'authored_state' in row
    return dict(block_count=len(rows), unique_block_ids=len({r['block_id'] for r in rows}),
                reconciled_cells=reconciled, block_counts=dict(Counter(r['block_id'] for r in rows)))


def is_complete(root, row):
    folder = root / 'frames' / row['id']
    try:
        receipt = read(folder / 'frame.json')
        return receipt['candidate'] == row and all(digest(folder / name) == sha for name, sha in receipt['files'].items())
    except (OSError, ValueError, KeyError):
        return False


def capture(root, plan, scenes, jar, args):
    with ZipFile(jar) as archive:
        meta = json.loads(archive.read('version.json'))
    meta['client_sha256'] = plan['client_sha256']
    all_rows = plan['images']
    for start in range(0, len(all_rows), args.batch_size):
        rows = [r for r in all_rows[start:start + args.batch_size] if not is_complete(root, r)]
        if not rows:
            continue
        if (root / 'stop-capture').exists():
            return
        attempt = next(root / 'batches' / f'{start:03d}-attempt-{n:03d}' for n in count(1)
                       if not (root / 'batches' / f'{start:03d}-attempt-{n:03d}').exists())
        attempt.mkdir(parents=True)
        views, expected = stage(attempt, rows, scenes, meta, plan['dataset_id'])
        command = [sys.executable, '-m', 'runtime.capture', 'capture', '--version', '26.3', '--run', str(attempt),
                   '--jar', str(jar), '--base-texel-cutouts', '--reconcile-neighbor-shapes', '--ready-settle', '--model-offsets',
                   '--resolution', *map(str, RESOLUTION)]
        print(f'Capturing batch {start // args.batch_size + 1}: {len(rows)} candidates', flush=True)
        with (attempt / 'runtime.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        failures = []
        for view in views:
            fid = view['id']
            raw = attempt / 'captures'
            try:
                pose = read(raw / f'{fid}.json')
                blocks = read(raw / f'{fid}-blocks.json')
                verified = verify_native(view, pose, blocks, expected[view['page']])
                folder = root / 'frames' / fid
                folder.mkdir(parents=True, exist_ok=True)
                shutil.copy2(raw / f'{fid}.png', folder / 'rgb.png')
                write(folder / 'camera.json', pose)
                write(folder / 'world-readback.json', blocks)
                candidate = next(row for row in rows if row['id'] == fid)
                write(folder / 'frame.json', dict(candidate=candidate, client_sha256=plan['client_sha256'],
                      recipe_sha256=plan['recipe_sha256'], verification=verified,
                      files={name: digest(folder / name) for name in ('rgb.png', 'camera.json', 'world-readback.json')}))
                print(f'Captured {fid} ({verified["unique_block_ids"]} block types)', flush=True)
            except (OSError, ValueError, KeyError) as exc:
                failures.append(dict(id=fid, error=str(exc)))
        write(attempt / 'result.json', dict(exit_code=result.returncode, failures=failures))
        if failures or result.returncode:
            raise RuntimeError(f'Batch requires repair; see {attempt}/result.json and client-run.log')


def export(root, plan, destination):
    missing = [r['id'] for r in plan['images'] if not is_complete(root, r)]
    if missing:
        raise ValueError(f'Cannot publish partial pilot: {len(missing)} missing frames')
    (destination / 'images').mkdir(parents=True, exist_ok=True)
    images = []
    for row in plan['images']:
        folder = root / 'frames' / row['id']
        image_name = f'images/{row["id"]}.webp'
        with Image.open(folder / 'rgb.png') as im:
            im.convert('RGB').save(destination / image_name, 'WEBP', lossless=True, method=4)
        images.append(dict(row, image=image_name, sha256=digest(destination / image_name),
                           source_rgb_sha256=digest(folder / 'rgb.png'), width=RESOLUTION[0], height=RESOLUTION[1],
                           block_stats=read(folder / 'frame.json')['verification']))
    manifest = dict(plan, images=images)
    write(destination / 'manifest.json', manifest)
    # Contact sheets are private review evidence, not supplied as reconstruction inputs.
    for tier in range(3):
        selected = [r for r in images if r['tier'] == tier]
        sheet = Image.new('RGB', (4 * 360, math.ceil(len(selected) / 4) * 250), '#151a21')
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(selected):
            with Image.open(destination / row['image']) as im:
                im.thumbnail((356, 222))
                x, y = index % 4 * 360, index // 4 * 250
                sheet.paste(im, (x, y))
                draw.text((x + 5, y + 224), row['title'], fill='white')
        sheet.save(root / f'contact-tier-{tier}.jpg', quality=90)
    write(root / 'review-summary.json', dict(dataset_id=plan['dataset_id'], images=len(images),
          tiers=dict(Counter(r['tier_label'] for r in images)), kinds=dict(Counter(r['kind'] for r in images)),
          native_receipts_verified=True, training_labels_generated=False, manifest_sha256=digest(destination / 'manifest.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'capture', 'export', 'verify'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scene', action='append', default=[])
    parser.add_argument('--lighting', choices=('balanced', 'both', 'noon-paired'), default='balanced')
    parser.add_argument('--batch-size', type=int, default=15)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--jar', type=Path)
    parser.add_argument('--dataset-id', help='Distinct feedback namespace for a new review round')
    parser.add_argument('--title', help='Display title for a new review round')
    parser.add_argument('--training-pilot', action='store_true', help='Freeze the 22-layout V2 training and validation cohort')
    args = parser.parse_args()
    from training.realistic_build_recipes import iter_scenes
    scenes = {s.id: s for s in iter_scenes()}
    if set(args.scene) - scenes.keys():
        parser.error('Unknown scene ID')
    selected = [s for s in scenes.values() if not args.scene or s.id in args.scene]
    if args.training_pilot:
        if args.scene:
            parser.error('The training pilot uses its fixed train and validation families')
        selected = [s for s in selected if s.id in PILOT_TRAIN | PILOT_VALIDATION]
        if len(selected) != 22 or len({s.family for s in selected}) != 22:
            raise ValueError('Training pilot scene inventory changed')
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    jar = (args.jar or discover('26.3')).resolve()
    with writer_lock(root):
        path = root / 'plan.json'
        if path.exists():
            plan = read(path)
            if ((args.dataset_id and args.dataset_id != plan['dataset_id'])
                    or (args.title and args.title != plan['title'])):
                parser.error('Review identity differs from the saved plan; use a fresh output root')
            if (plan['recipe_sha256'] != digest(REPO / 'training/realistic_build_recipes.py')
                    or plan['client_sha256'] != digest(jar)
                    or plan.get('capture_sha256') != digest(Path(__file__))
                    or plan.get('world_generator_sha256') != digest(REPO / 'calibration/world.py')):
                raise ValueError('Frozen plan changed; use a fresh output root after recipe, capture or client changes')
        else:
            if args.action not in ('plan', 'capture'):
                parser.error('No frozen capture plan exists')
            plan = new_plan(selected, jar, 'noon-paired' if args.training_pilot else args.lighting,
                            args.dataset_id or ('realistic-training-pilot-v2' if args.training_pilot else DATASET),
                            args.title or ('Realistic V2 training pilot' if args.training_pilot else 'Realistic Minecraft build review'),
                            pilot=args.training_pilot)
            write(path, plan)
            shutil.copy2(REPO / 'training/realistic_build_recipes.py', root / 'recipe.py')
        if args.action == 'capture':
            capture(root, plan, scenes, jar, args)
        if args.action == 'export':
            if not args.destination:
                parser.error('--destination is required')
            export(root, plan, args.destination.resolve())
        complete = sum(is_complete(root, r) for r in plan['images'])
        print(json.dumps(dict(planned=len(plan['images']), verified=complete, root=str(root))))
        if args.action == 'verify' and complete != len(plan['images']):
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
