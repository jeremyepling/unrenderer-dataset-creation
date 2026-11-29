"""Inventory and retire leftover raw dusk PNGs from canonical native attempts."""
import argparse
import hashlib
import json
from pathlib import Path

from training.visible_block_native import write


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retire(root, *, apply=False):
    root = root.resolve(strict=True)
    archive = root / "lighting-dusk-replacement-v2"
    before = json.loads((root / "lighting-continuation-v1/plan-original.json").read_bytes())
    ids = {v["id"] for batch in before["batches"] for v in batch if v["lighting"] == "dusk"}
    files = {}
    for image in (root / "batches").rglob("*-dusk.png"):
        rel = image.relative_to(root)
        if (image.resolve(strict=True) != image or image.stem not in ids or
                rel.parts[2:-1] not in {("captures",), ("client", "screenshots")}):
            raise ValueError(f"Unrecognized attempt image; inspect before retirement: {image}")
        files[rel.as_posix()] = sha(image)
    if not apply:
        return {"attempt_pngs": len(files), "unique_views": len({Path(key).stem for key in files})}
    # A completed replacement may have different pixels. Require the same view ID,
    # an admitted afternoon readback and the exact saved afternoon PNG checksum.
    verified = archive / "verified-replacements.json"
    proof_sha = sha(verified)
    proof = json.loads(verified.read_bytes())
    mapping = json.loads((archive / "id-mapping.json").read_bytes())
    if (proof["plan_sha256"] != sha(root / "plan.json") or
            set(proof["per_id"]) != set(mapping) or proof["replaced_frames"] != len(mapping)):
        raise ValueError("Replacement verification differs from the active plan or mapping")
    target = archive / "attempt-png-retirement.json"
    journal = (json.loads(target.read_bytes()) if target.exists() else
               {"verified_replacements_sha256": proof_sha, "files": files})
    if (journal["verified_replacements_sha256"] != proof_sha or
            any(journal["files"].get(k) != v for k, v in files.items())):
        raise ValueError("Retirement journal differs from the on-disk inputs")
    for key in files:
        fid = Path(key).stem
        replacement = fid.removesuffix("-dusk") + "-afternoon"
        if mapping.get(fid) != replacement or proof["per_id"][fid]["new_id"] != replacement:
            raise ValueError(f"Unexpected replacement for {fid}")
        folder = root / "frames" / replacement
        receipt = json.loads((folder / "frame.json").read_bytes())
        camera = json.loads((folder / "camera.json").read_bytes())
        if (sha(folder / "frame.json") != proof["per_id"][fid]["receipt_sha256"] or
                receipt["id"] != replacement or camera["clock_ticks"] != 11400 or
                sha(folder / "rgb.png") != receipt["files"]["rgb.png"]):
            raise ValueError(f"Afternoon receipt or image differs for {fid}")
    write(target, journal)
    for key in files:
        (root / key).unlink()
    journal.update(removed=len(journal["files"]), remaining=len(list((root / "batches").rglob("*-dusk.png"))))
    write(target, journal)
    return {k: v for k, v in journal.items() if k != "files"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--apply", action="store_true", help="Finish retirement after replacement verification")
    args = parser.parse_args()
    print(json.dumps(retire(args.dataset, apply=args.apply), indent=2))
