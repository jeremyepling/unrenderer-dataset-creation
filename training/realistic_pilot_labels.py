"""Label verified native realistic-build captures and emit a compact batch report."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from engine.atlas import digest, discover
from training.decorative_labels import VanillaModels, write_labels
from training.realistic_build_review import is_complete, read, write
from training.visible_block_capture import writer_lock


def model_gaps(folder, images, jar):
    checked, gaps = set(), {}
    with ZipFile(jar) as archive:
        models = VanillaModels(archive, cutouts=True, realistic=True)
        for row in images:
            for block in read(folder / row['id'] / 'world-readback.json'):
                key = (block['block_id'], block['state'])
                if key in checked or block['block_id'] == 'air':
                    continue
                checked.add(key)
                try:
                    models.resolve(block)
                except (ValueError, KeyError) as exc:
                    gaps[block['state']] = str(exc)
    return gaps


def label_frame(row, *, source, frames, jar):
    native = source / 'frames' / row['id']
    pose = read(native / 'camera.json')
    states = {(b['x'], b['y'], b['z']): b for b in read(native / 'world-readback.json')}
    if any('model_offset' not in block or 'skipped_faces' not in block for block in states.values()):
        raise ValueError(f'Native model offsets and face skips are missing: {row["id"]}')
    origin = [min(point[axis] for point in states) for axis in range(3)]
    receipt_hash = digest(native / 'frame.json')
    target = frames / row['id']
    if target.exists():
        receipt = read(target / 'labels-receipt.json')
        if (receipt['native_receipt_sha256'] != receipt_hash or
                any(digest(target / name) != sha for name, sha in receipt['files'].items())):
            raise ValueError(f'Existing labels do not match the capture: {row["id"]}')
    else:
        with TemporaryDirectory(dir=frames) as temp:
            staged = Path(temp) / 'labels'
            counts = write_labels(pose, states, origin, staged, jar=jar, cutouts=True, realistic=True)
            with Image.open(native / 'rgb.png') as rgb, np.load(staged / 'labels.npz') as raster:
                owners, depth = raster['face_id'], raster['depth_z']
                foreground = owners > 0
                if (list(rgb.size) != pose['image_size'] or owners.shape != depth.shape or
                        owners.shape != (rgb.height, rgb.width) or not foreground.any() or
                        not np.isfinite(depth[foreground]).all() or (depth[foreground] <= 0).any() or
                        not np.isnan(depth[~foreground]).all()):
                    raise ValueError(f'Invalid visibility raster: {row["id"]}')
            receipt = dict(id=row['id'], native_receipt_sha256=receipt_hash, counts=counts,
                           files={name: digest(staged / name) for name in ('labels.json', 'labels.npz')})
            if 'split' in row:
                for name in ('rgb.png', 'camera.json', 'world-readback.json'):
                    shutil.copy2(native / name, staged / name)
                    receipt['files'][name] = digest(staged / name)
                write(staged / 'frame.json', dict(row, native_receipt_sha256=receipt_hash,
                                                 counts=counts, files=receipt['files']))
            write(staged / 'labels-receipt.json', receipt)
            staged.rename(target)
    return receipt


def label_frames(images, *, source, frames, jar, workers):
    process = partial(label_frame, source=source, frames=frames, jar=jar)
    if workers == 1:
        yield from map(process, images)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(process, images, chunksize=2)


def label_batch(source, output, jar, *, completed_only=False, workers=1):
    plan = read(source / 'plan.json')
    if digest(jar) != plan['client_sha256']:
        raise ValueError('Label assets must come from the client used for capture')
    images = [row for row in plan['images'] if is_complete(source, row)]
    if not images or (not completed_only and len(images) != len(plan['images'])):
        raise ValueError('Complete and verify the native capture before labeling')

    gaps = model_gaps(source / 'frames', images, jar)
    if gaps:
        report = output / 'unsupported-models.json'
        write(report, gaps)
        raise SystemExit(f'{len(gaps)} unsupported block states. See {report}')

    frames = output / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    results = []
    snapshots = {split: [] for split in ('train', 'validation')}
    receipts = label_frames(images, source=source, frames=frames, jar=jar, workers=workers)
    for row, receipt in zip(images, receipts, strict=True):
        target = frames / row['id']
        results.append(receipt)
        if 'split' in row:
            snapshots[row['split']].append(dict(id=row['id'], family=row['family'],
                                               frame_sha256=digest(target / 'frame.json')))

    report = dict(dataset_id=plan['dataset_id'], plan_sha256=digest(source / 'plan.json'),
                  frames_labeled=len(results), planned=len(plan['images']),
                  splits={split: len(entries) for split, entries in snapshots.items()},
                  lighting=dict(Counter(row['lighting'] for row in images)),
                  frames=results)
    if len(images) == len(plan['images']):
        for split, entries in snapshots.items():
            if entries:
                write(output / f'{split}.json', dict(frames=entries))
    write(output / 'summary.json', report)
    print(f'{report["dataset_id"]}: {len(results)} labeled frames · {report["lighting"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jar', type=Path)
    parser.add_argument('--completed-only', action='store_true', help='Label verified frames while capture continues')
    parser.add_argument('--workers', type=int, default=1, help='Independent raster workers')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('At least one label worker is required')
    source, output = args.source.resolve(), args.out.resolve()
    if source == output:
        parser.error('Use a separate output directory for labels')
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output):
        label_batch(source, output, args.jar or discover('26.3'), completed_only=args.completed_only,
                    workers=args.workers)


if __name__ == '__main__':
    main()
