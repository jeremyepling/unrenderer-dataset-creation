"""Label verified native realistic-build captures and emit a compact batch report."""

import argparse
from collections import Counter
from pathlib import Path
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
        models = VanillaModels(archive, cutouts=True)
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


def label_batch(source, output, jar):
    plan = read(source / 'plan.json')
    if digest(jar) != plan['client_sha256']:
        raise ValueError('Label assets must come from the client used for capture')
    if not plan['images'] or any(not is_complete(source, row) for row in plan['images']):
        raise ValueError('Complete and verify the native capture before labeling')

    gaps = model_gaps(source / 'frames', plan['images'], jar)
    if gaps:
        report = output / 'unsupported-models.json'
        write(report, gaps)
        raise SystemExit(f'{len(gaps)} unsupported block states. See {report}')

    frames = output / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    results = []
    for row in plan['images']:
        native = source / 'frames' / row['id']
        pose = read(native / 'camera.json')
        states = {(b['x'], b['y'], b['z']): b for b in read(native / 'world-readback.json')}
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
                counts = write_labels(pose, states, origin, staged, jar=jar, cutouts=True)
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
                write(staged / 'labels-receipt.json', receipt)
                staged.rename(target)
        results.append(receipt)

    report = dict(dataset_id=plan['dataset_id'], plan_sha256=digest(source / 'plan.json'),
                  frames_labeled=len(results), lighting=dict(Counter(row['lighting'] for row in plan['images'])),
                  frames=results)
    write(output / 'summary.json', report)
    print(f'{report["dataset_id"]}: {len(results)} labeled frames · {report["lighting"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jar', type=Path)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.out.resolve()
    if source == output:
        parser.error('Use a separate output directory for labels')
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output):
        label_batch(source, output, args.jar or discover('26.3'))


if __name__ == '__main__':
    main()
