from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from training.visible_block_native import write
from training.visible_block_retired_attempts import retire, sha


class RetiredAttemptTests(TestCase):
    def test_deletion_needs_verified_replacement_and_is_resumable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old, new = "house-left-dusk", "house-left-afternoon"
            (root/"lighting-continuation-v1").mkdir()
            write(root/"lighting-continuation-v1/plan-original.json",
                  {"batches": [[{"id": old, "lighting": "dusk"}]]})
            attempt = root/"batches/batch-001-attempt-001/captures"
            attempt.mkdir(parents=True)
            legacy = attempt/(old+".png")
            legacy.write_bytes(b"original")
            kept = attempt/"house-left-noon.png"
            kept.write_bytes(b"keep")
            self.assertEqual(retire(root)["attempt_pngs"], 1)
            with self.assertRaises(FileNotFoundError):
                retire(root, apply=True)
            self.assertTrue(legacy.exists())
            archive = root/"lighting-dusk-replacement-v2"
            archive.mkdir()
            write(archive/"id-mapping.json", {old: new})
            write(root/"plan.json", {"batches": []})
            folder = root/"frames"/new
            folder.mkdir(parents=True)
            (folder/"rgb.png").write_bytes(b"afternoon")
            write(folder/"frame.json", {"id": new, "files": {"rgb.png": sha(folder/"rgb.png")}})
            write(archive/"verified-replacements.json", {
                "replaced_frames": 1, "plan_sha256": sha(root/"plan.json"),
                "per_id": {old: {"new_id": new, "receipt_sha256": sha(folder/"frame.json")}}})
            write(folder/"camera.json", {"clock_ticks": 12400})
            with self.assertRaisesRegex(ValueError, "Afternoon"):
                retire(root, apply=True)
            self.assertTrue(legacy.exists())
            write(folder/"camera.json", {"clock_ticks": 11400})
            landed = retire(root, apply=True)
            self.assertEqual(landed["removed"], 1)
            self.assertFalse(legacy.exists())
            self.assertEqual(kept.read_bytes(), b"keep")
            self.assertEqual(retire(root, apply=True), landed)
