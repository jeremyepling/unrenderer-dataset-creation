"""Exercise rekeying, interrupted activation, and verification-before-delete."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from engine.atlas import digest
from training.front_labels import CAMERA_FIELDS, FILES, read
from training.visible_block_dusk_replacement import ARCHIVE, activate, cleanup, derive, verify_plan
from training.visible_block_lighting_continuation import ARCHIVE as FIRST, prepare
from training.visible_block_native import replacement_skylight_corrections, verify_parent, write
from training.visible_block_recipes import CLOCK


def pair(prefix, second, split):
    return [dict(id=f"{prefix}-{light}", lighting=light, clock_ticks=CLOCK[light],
                 parent_id=f"{prefix}-noon", split=split, layout=prefix, palette=0,
                 member=0, angle="left", angle_deg=12) for light in ("noon",second)]


def staged_v1(root):
    historical = pair("one","dusk","train")+pair("two","dusk","validation")
    pending = pair("new","dusk","test")
    base = dict(batches=[historical,pending],suite="full",frame_count=6,layout_count=3,
                client_sha256="test-client",profile="test-profile")
    (root/FIRST).mkdir()
    write(root/FIRST/"plan-original.json",base)
    pins = {}
    for view in historical:
        folder = root/"frames"/view["id"]
        folder.mkdir(parents=True)
        for file in FILES:
            (folder/file).write_bytes(f"{view['id']}-{file}".encode())
        write(folder/"frame.json",dict(view,client_sha256=base["client_sha256"],profile=base["profile"],
            framing={"accepted":True}, files={file:digest(folder/file) for file in FILES}))
        pins[view["id"]] = digest(folder/"frame.json")
    effective,_ = prepare(root,base,pins)
    write(root/"report.json",dict(plan_sha256=digest(root/"plan.json"),captured_frames=4,
        captured_by_split={"train":2,"validation":2},failed_frames={},active_attempts=[]))
    return effective, pins


class DuskReplacementTest(unittest.TestCase):
    def test_skylight_correction_requires_empty_vertical_column_and_identical_state(self):
        old = dict(x=1, y=145, z=16, block_id="oak_stairs", state="outer_left",
                   authored_state="straight", south_sky_light=0, south_block_light=0)
        new = dict(old, south_sky_light=15)
        self.assertEqual(replacement_skylight_corrections([old], [new]),
                         [dict(xyz=[1, 145, 16], south_xyz=[1, 145, 17], before=0, after=15)])
        for before, after in [
            ([new], [old]),
            ([old], [dict(new, south_sky_light=14)]),
            ([old], [dict(new, south_block_light=1)]),
            ([old], [dict(new, state="outer_right")]),
            ([old], [dict(new, authored_state="outer_right")]),
            ([old], [dict(new, block_id="stone")]),
            ([old], [dict(new, x=2)]),
        ]:
            with self.subTest(after=after), self.assertRaises(ValueError):
                replacement_skylight_corrections(before, after)
        for y in (145, 146):
            obstruction = dict(old, y=y, z=17, block_id="stone")
            with self.assertRaises(ValueError):
                replacement_skylight_corrections([old, obstruction], [new, obstruction])

    def test_parent_exception_requires_mapping_and_both_historical_readbacks(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "frames" / "one-noon"
            parent.mkdir(parents=True)
            pose = dict.fromkeys(CAMERA_FIELDS, 0)
            origin = [1, 145, 16]
            row = dict(x=1, y=145, z=16, block_id="stone", state="stone",
                       south_sky_light=0, south_block_light=0)
            write(parent / "camera.json", pose)
            write(parent / "frame.json", dict(origin_world=origin, lighting="noon"))
            write(parent / "world-readback.json", [row])
            candidate = [dict(row, south_sky_light=15)]
            view = dict(id="one-afternoon", lighting="afternoon", origin_world=origin)
            original = root / ARCHIVE / "recovery" / "one-dusk"
            original.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "geometry changed"):
                verify_parent(view, pose, parent, candidate, root)
            write(root / ARCHIVE / "id-mapping.json", {"one-dusk": "one-afternoon"})
            write(original / "world-readback.json", candidate)
            with self.assertRaisesRegex(ValueError, "Historical readbacks disagree"):
                verify_parent(view, pose, parent, candidate, root)
            write(original / "world-readback.json", [row])
            record, changes = verify_parent(view, pose, parent, candidate, root)
            self.assertEqual(record["lighting"], "noon")
            self.assertEqual(len(changes), 1)
            old_digest = digest(original / "world-readback.json")
            write(root / ARCHIVE / "dusk-receipts.json",
                  {"one-dusk": {"frame": {"files": {"world-readback.json": old_digest}}}})
            proof = dict(new_id="one-afternoon", verified_open_sky_corrections=changes)
            write(root / ARCHIVE / "verified-replacements.json", {"per_id": {"one-dusk": proof}})
            (original / "world-readback.json").unlink()
            self.assertEqual(verify_parent(view, pose, parent, candidate, root), (record, changes))
            with self.assertRaisesRegex(ValueError, "Archived receipt does not prove"):
                verify_parent(view, pose, parent, [row], root)
            write(root / ARCHIVE / "verified-replacements.json",
                  {"per_id": {"one-dusk": dict(proof, verified_open_sky_corrections=[])}})
            with self.assertRaisesRegex(ValueError, "Archived receipt does not prove"):
                verify_parent(view, pose, parent, candidate, root)

    def test_interrupted_activation_resumes_exact_frame_moves(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            base,pins = staged_v1(root)
            current_bytes = (root/"plan.json").read_bytes()
            rename = Path.rename
            def once(source, target):
                if source.name == "two-dusk":
                    raise RuntimeError("interrupted")
                return rename(source,target)
            with patch.object(Path,"rename",once):
                with self.assertRaisesRegex(RuntimeError,"interrupted"):
                    activate(root,2)
            archive = root/ARCHIVE
            self.assertTrue((archive/"recovery"/"one-dusk"/"rgb.png").is_file())
            info = activate(root,2)
            self.assertEqual(info,activate(root,2))
            self.assertEqual((archive/"plan-before-replacement.json").read_bytes(),current_bytes)
            active = read(root/"plan.json")
            verified = verify_plan(root,active)
            self.assertEqual(verified,{fid:d for fid,d in pins.items() if fid.endswith("-noon")})
            self.assertEqual(read(archive/"id-mapping.json"),{"one-dusk":"one-afternoon","two-dusk":"two-afternoon"})
            self.assertEqual([v["parent_id"] for v in active["batches"][0]],["one-noon"]*2+["two-noon"]*2)
            self.assertEqual(active["batches"][1],base["batches"][1])
            self.assertEqual(Counter(v["split"] for b in active["batches"] for v in b),
                             Counter(v["split"] for b in base["batches"] for v in b))

    def test_post_cleanup_exact_readback_allows_pinned_historical_byte_differences(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "frames" / "one-noon"
            parent.mkdir(parents=True)
            archive = root / ARCHIVE
            archive.mkdir()
            pose = dict.fromkeys(CAMERA_FIELDS, 0)
            origin = [1, 145, 16]
            rows = [dict(x=1, y=145, z=16, block_id="stone", state="stone",
                         south_sky_light=0, south_block_light=0)]
            write(parent / "camera.json", pose)
            write(parent / "frame.json", dict(origin_world=origin, lighting="noon"))
            write(parent / "world-readback.json", rows)
            historical = archive / "historical.json"
            historical.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            self.assertEqual(read(historical), read(parent / "world-readback.json"))
            self.assertNotEqual(digest(historical), digest(parent / "world-readback.json"))
            write(archive / "dusk-receipts.json",
                  {"one-dusk": {"frame": {"files": {"world-readback.json": digest(historical)}}}})
            write(archive / "id-mapping.json", {"one-dusk": "one-afternoon"})
            proof = dict(new_id="one-afternoon", verified_open_sky_corrections=[])
            write(archive / "verified-replacements.json", {"per_id": {"one-dusk": proof}})
            view = dict(id="one-afternoon", lighting="afternoon", origin_world=origin)
            _, corrections = verify_parent(view, pose, parent, rows, root)
            self.assertEqual(corrections, [])
            with self.assertRaisesRegex(ValueError, "Archived receipt does not prove"):
                verify_parent(view, pose, parent, [dict(rows[0], south_sky_light=15)], root)

    def test_cleanup_waits_for_all_pair_comparisons_and_can_resume(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            staged_v1(root)
            activate(root,2)
            archive = root/ARCHIVE
            plan_sha = digest(root/"plan.json")
            audit = root/"audit-final.json"
            for view in (v for b in read(root/"plan.json")["batches"] for v in b if not v["id"].endswith("-noon")):
                folder = root/"frames"/view["id"]
                folder.mkdir()
                write(folder/"frame.json",view)
            splits = {"train":2,"validation":2,"test":2}
            write(root/"report.json",dict(plan_sha256=plan_sha,captured_frames=6,pending_frames=0,
                                        failed_frames={},active_attempts=[],captured_by_split=splits))
            write(audit,dict(plan_sha256=plan_sha,valid_frames=6,failed={},by_split=splits))
            def compare(_plan, candidate, _old, view, _source):
                return dict(new_id=view["id"],split=view["split"],receipt_sha256=digest(candidate/"frame.json"))
            with patch("training.visible_block_dusk_replacement.compare_frame",side_effect=ValueError("bad RGB")):
                with self.assertRaisesRegex(ValueError,"bad RGB"):
                    cleanup(root,audit)
            self.assertTrue(all((archive/"recovery"/fid/"rgb.png").exists() for fid in ("one-dusk","two-dusk")))
            with patch("training.visible_block_dusk_replacement.compare_frame",side_effect=compare):
                proof = cleanup(root,audit)
            self.assertEqual(proof["deleted_dusk_payloads"],2)
            self.assertEqual(proof,cleanup(root,audit))
            self.assertTrue((root/"frames"/"one-noon"/"rgb.png").is_file())
            self.assertEqual(list((archive/"recovery").iterdir()),[])

    def test_replacement_rejects_duplicate_existing_afternoon(self):
        base = {"batches":[pair("v","dusk","train")+[pair("v","afternoon","train")[1]]]}
        with self.assertRaisesRegex(ValueError,"collide"):
            derive(base,{"v-noon":"pin"},"before","pins","dusk")


if __name__ == "__main__":
    unittest.main()
