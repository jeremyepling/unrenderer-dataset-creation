"""Freeze captured views and switch only pending exposures to morning/afternoon."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from training.front_labels import CAMERA_FIELDS
from training.visible_block_audit import check_lighting
from training.visible_block_capture import recover
from training.visible_block_lighting_continuation import ARCHIVE, derive, fresh_plan, verified_plan
from training.visible_block_native import write
from training.visible_block_recipes import CLOCK
from engine.atlas import digest


def pair(prefix, primary, secondary, split="train"):
    return [dict(id=f"{prefix}-{light}", parent_id=f"{prefix}-{primary}", lighting=light,
                 clock_ticks=CLOCK[light], split=split, layout=prefix, angle_deg=11, member=0)
            for light in (primary,secondary)]


class LightingContinuationTest(unittest.TestCase):
    def test_complete_partial_and_fresh_pairs_preserve_counts_and_ids(self):
        previous = pair("complete","noon","dusk")
        partial = pair("partial","noon","dusk","validation")
        fresh = pair("fresh","noon","morning","test")
        aft = pair("aft","afternoon","morning","test")
        pinned = {v["id"]:"pinned" for v in previous + partial[:1] + aft[:1]}
        base = dict(batches=[previous + partial,fresh + aft],frame_count=8)
        changed, mapping = derive(base,pinned,"original","pins")
        actual = [v for batch in changed["batches"] for v in batch]
        self.assertEqual(changed["batches"][0][:3],previous+partial[:1])
        self.assertEqual([(v["id"],v["parent_id"]) for v in actual[3:]],
             [("partial-afternoon","partial-noon"),("fresh-morning","fresh-morning"),
              ("fresh-afternoon","fresh-morning"),("aft-afternoon","aft-afternoon"),("aft-morning","aft-afternoon")])
        self.assertEqual(Counter(v["split"] for v in actual),Counter(v["split"] for v in previous+partial+fresh+aft))
        self.assertEqual(mapping,{"partial-dusk":"partial-afternoon","fresh-morning":"fresh-morning",
                                  "fresh-noon":"fresh-afternoon","aft-morning":"aft-morning"})

    def test_archived_retry_is_idempotent_and_pins_cannot_be_recaptured(self):
        base = dict(batches=[pair("v","noon","dusk")],client_sha256="client")
        pinned = {"v-noon":"pinned"}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root/ARCHIVE
            archive.mkdir()
            original, pins = archive/"plan-original.json",archive/"admitted-receipts.json"
            write(original,base)
            write(pins,pinned)
            effective, mapping = derive(base,pinned,digest(original),digest(pins))
            write(archive/"id-mapping.json",mapping)
            self.assertEqual(verified_plan(root,effective,base),pinned)
            self.assertEqual(verified_plan(root,effective,base),pinned)
            with patch("training.visible_block_capture.is_complete",return_value=False):
                with self.assertRaisesRegex(ValueError,"Frozen admitted frame needs repair"):
                    recover(root,effective,pinned)
            self.assertFalse((root/"quarantine").exists())

    def test_new_smoke_root_starts_with_allowed_lights(self):
        base = dict(suite="smoke",batches=[pair("smoke","noon","dusk")])
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = fresh_plan(root,base)
            self.assertEqual([v["lighting"] for v in plan["batches"][0]],["morning","afternoon"])
            self.assertEqual(verified_plan(root,plan,base),{})

    def test_afternoon_reference_reports_actual_morning_difference(self):
        a, b = pair("v","afternoon","morning")
        for v in (a,b):
            v["files"] = {"labels.npz":"shared geometry"}
        b.update(lighting_reference="afternoon",mean_abs_visible_rgb_change_from_reference=9.0)
        pose = {key:1 for key in CAMERA_FIELDS}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for view, color in ((a,25),(b,34)):
                folder = root/view["id"]
                folder.mkdir()
                write(folder/"frame.json",view)
                write(folder/"camera.json",pose)
                write(folder/"world-readback.json",[])
                Image.new("RGB",(2,2),(color,)*3).save(folder/"rgb.png")
            check_lighting(root/b["id"],b,pose,np.ones((2,2),dtype=np.uint16))
            with self.assertRaisesRegex(ValueError,"incorrect measured lighting reference"):
                check_lighting(root/b["id"],dict(b,lighting_reference="noon"),pose,np.ones((2,2),dtype=np.uint16))


if __name__ == "__main__":
    unittest.main()
