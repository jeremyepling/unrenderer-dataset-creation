"""Check capture admission and hash-verified restart without opening Minecraft."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from engine.atlas import digest
from training.front_labels import FILES
from training.visible_block_capture import CaptureProgress, main, recover, run_batches
from training.visible_block_native import PROFILE, retry_file_access, verify_effective_scene, write


class VisibleBlockCaptureTest(unittest.TestCase):
    def test_six_resume_workers_share_one_aggregate_report(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            batches = [[dict(id=str(i), split=("train", "validation")[i % 2])] for i in range(6)]
            plan = dict(suite="smoke", batches=batches, layout_count=6, frame_count=6)
            write(root / "plan.json", plan)
            progress = CaptureProgress(root, plan, set(), {})
            barrier = Barrier(6, timeout=10)

            def run(_root, number, batch, _layouts, shared, _plan, _args):
                barrier.wait()  # All independent batches share one coordinator.
                with shared.lock:
                    shared.complete.add(batch[0]["id"])
                    shared.active.add(str(number))
                shared.publish(force=True)
                with shared.lock:
                    shared.active.remove(str(number))
                return False

            def execute(args):
                self.assertEqual(args.action, "resume")
                self.assertEqual(args.workers, 6)
                run_batches(root, list(enumerate(batches, 1)), {}, progress, plan, args)
                return 0

            with (patch("training.visible_block_capture.run_batch", side_effect=run) as start,
                  patch("training.visible_block_capture.execute", side_effect=execute)):
                self.assertEqual(main(["resume", "--workers", "6"]), 0)
            self.assertEqual(start.call_count, 6)
            report = progress.publish(force=True)
            self.assertEqual(report["captured_by_split"], {"train": 3, "validation": 3})
            self.assertEqual(report["active_attempts"], [])

    def test_shared_stop_marker_prevents_pending_batch_launches(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "stop-capture"
            marker.touch()
            progress = CaptureProgress(root, {}, set(), {})
            with patch("training.visible_block_capture.run_batch") as start:
                run_batches(root, [(1, [{"id": "one"}]), (2, [{"id": "two"}])], {}, progress, {},
                            SimpleNamespace(workers=2, max_attempts=1))
            self.assertTrue(progress.stop.is_set())
            self.assertFalse(marker.exists())
            start.assert_not_called()

    def test_retries_transient_native_sharing_error(self):
        succeed = Mock(side_effect=[PermissionError("share lock"), FileNotFoundError("rename"), "complete"])
        reject = Mock(side_effect=ValueError("wrong pose"))
        with patch("training.visible_block_native.sleep") as sleep:
            self.assertEqual(retry_file_access(succeed), "complete")
            with self.assertRaises(ValueError):
                retry_file_access(reject)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(reject.call_count, 1)

    def test_resume_only_quarantines_incomplete_or_changed_frames(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            views = [{"id": fid, "split": "train"} for fid in ("good", "damaged", "missing")]
            for view in views[:2]:
                frame = root / "frames" / view["id"]
                frame.mkdir(parents=True)
                for name in FILES:
                    (frame / name).write_text(name, encoding="utf-8")
                write(frame / "frame.json", dict(view, client_sha256="client", profile=PROFILE,
                      framing={"accepted": True}, files={name: digest(frame / name) for name in FILES}))
            (root / "frames/damaged/rgb.png").write_bytes(b"interrupted write")
            plan = dict(client_sha256="client", batches=[views])
            self.assertEqual(recover(root, plan), {"good"})
            self.assertTrue((root / "quarantine/damaged.1/rgb.png").is_file())
            self.assertTrue((root / "frames/good/rgb.png").is_file())
            self.assertEqual(recover(root, plan), {"good"})

    def test_neighbor_admission_uses_effective_shape_and_protects_facing(self):
        view = dict(id="stairs", clock_ticks=6000)
        pose = dict(id="stairs", minecraft_version="26.3", raining=False, thundering=False,
                    clock_ticks=6000, clouds="off", resource_packs=["vanilla"], hud_hidden=True)
        point = 385, 145, 16
        authored = "oak_stairs[facing=north,half=bottom,shape=inner_left,waterlogged=false]"
        effective = authored.replace("inner_left", "straight")
        expected = {point: dict(block_id="oak_stairs", expected=authored)}
        row = dict(zip("xyz", point), block_id="oak_stairs", state=effective, authored_state=authored)
        admitted = verify_effective_scene(view, pose, [row], expected)
        self.assertEqual(admitted[point]["state"], effective)
        row["state"] = effective.replace("north", "east")
        with self.assertRaisesRegex(ValueError, "Unexpected neighbor shape change"):
            verify_effective_scene(view, pose, [row], expected)


if __name__ == "__main__":
    unittest.main()
