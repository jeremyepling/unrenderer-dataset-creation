"""Dataset-integrity shard reconciliation and repair fingerprint tests."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.front_labels import FILES
from training.visible_block_audit_stream import (
    COUNTER_FIELDS, MIN_FIELDS, SUM_FIELDS, audit_batch, combine, fingerprint, geometry_light_coverage, init_worker,
)
from training.visible_block_native import write


class StreamingAuditTest(unittest.TestCase):
    def test_changed_receipt_or_asset_invalidates_a_batch(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = root / "frames" / "frame"
            frame.mkdir(parents=True)
            write(frame / "frame.json", {"rgb_sha256": "initial"})
            for name in FILES:
                (frame / name).write_bytes(b"capture data")
            original = fingerprint(root, ["frame"])
            self.assertEqual(original, fingerprint(root, ["frame"]))
            write(frame / "frame.json", {"rgb_sha256": "repaired"})
            repaired = fingerprint(root, ["frame"])
            self.assertNotEqual(original, repaired)
            png = frame / "rgb.png"
            mtime = png.stat().st_mtime_ns
            png.write_bytes(b"repair data!")
            os.utime(png, ns=(mtime, mtime + 10_000_000))
            self.assertNotEqual(repaired, fingerprint(root, ["frame"]))

    def test_global_split_and_pose_checks_across_shards(self):
        plan = dict(frame_count=2, batches=[[{"id": "first", "split": "train"}],
                                           [{"id": "second", "split": "validation"}]])
        def shard(number, split, clearance, pose):
            summary = {field: {} for field in COUNTER_FIELDS}
            summary.update({field: 1 for field in SUM_FIELDS})
            summary.update({field: clearance for field in MIN_FIELDS})
            summary.update(by_split={split: 1}, failed={},
                           components=dict(layout_splits={"shared": [split]},
                                           family_splits={"family": [split]},
                                           matched_poses=[(["shared", 0, "left", "noon"], pose)],
                                           lightning_rod_cases={"server_frames": ["rod"], "visible_frames": []}))
            return dict(number=number, summary=summary)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            write(root / "plan.json", plan)
            report = combine(root, plan, [shard(2, "validation", .04, [1.04]), shard(1, "train", .06, [1.0])])
        self.assertEqual(report["valid_frames"], 2)
        self.assertEqual(report["by_split"], report["expected_by_split"])
        self.assertEqual(report["smallest_edge_clearance_fraction"], .04)
        self.assertEqual(report["layouts_in_multiple_splits"], ["shared"])
        self.assertEqual(report["families_in_multiple_splits"], ["family"])
        self.assertEqual(report["matched_pose_failures"], [("shared", 0, "left", "noon")])
        self.assertEqual(report["lightning_rod_cases"]["server_frames"], ["rod"])

    def test_cutover_counts_only_shared_geometry_lights(self):
        rows = [dict(layout=layout,palette=0,angle="left",member=member,lighting=light)
                for layout, variants in (("old", (("noon","dusk"),("noon","dusk"))),
                                         ("cutover", (("noon","morning"),("morning","afternoon"))))
                for member,lights in enumerate(variants) for light in lights]
        self.assertEqual(geometry_light_coverage({"batches":[rows]}),{"2":1,"1":1})

    def test_historical_reuse_keeps_provenance_and_rechecks_a_repair(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = root/"frames"/"one"
            out = root/"new"
            frame.mkdir(parents=True)
            (out/"batches").mkdir(parents=True)
            write(frame/"frame.json",{"original":True})
            for file in FILES:
                (frame/file).write_bytes(b"historical capture")
            old = root/"historical.json"
            summary = dict(plan_sha256="old-plan",failed={},frames_checked=1,valid_frames=1)
            write(old,dict(number=1,summary=summary,input_sha256=fingerprint(root,["one"]),
                           source_sha256="historical-source",worker_seconds=10))
            init_worker({}, "new-source", {1:(old,"old-plan")})
            with patch("training.visible_block_audit_stream.audit",return_value=summary) as audit:
                receipt = audit_batch(root,out,1,["one"])
                self.assertEqual(receipt["historical_reuse"]["source_sha256"],"historical-source")
                self.assertEqual(receipt["worker_seconds"],0.)
                audit.assert_not_called()
                write(frame/"frame.json",{"repaired":True})
                receipt = audit_batch(root,out,1,["one"])
                self.assertNotIn("historical_reuse",receipt)
                audit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
