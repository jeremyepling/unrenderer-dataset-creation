import unittest
from collections import Counter

from training.visible_block_recipe_audit import audit_recipes, geometry_signature
from training.visible_block_recipes import EXPECTED_FRAMES, SPEC, iter_layouts


class VisibleBlockRecipeTests(unittest.TestCase):
    def test_geometry_fingerprint_survives_rotation_reflection_and_translation(self):
        shape = {(0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 3), (0, 2, 2)}
        transformed = {(z + 12, 6 - x, y - 3) for x, y, z in shape}
        self.assertEqual(geometry_signature(shape), geometry_signature(transformed))
        self.assertNotEqual(geometry_signature(shape), geometry_signature(shape - {(0, 2, 2)}))

    def test_cohort_coverage_and_split_integrity(self):
        audit = audit_recipes()
        self.assertEqual(audit["frames"], EXPECTED_FRAMES)
        self.assertEqual(audit["by_split"], {"train": 18432, "validation": 4608, "test": 4608})
        self.assertEqual(audit["frames_by_light"], {"noon": 13824, "morning": 4608,
                                                   "afternoon": 4608, "dusk": 4608})
        self.assertEqual(set(audit["frames_by_palette"].values()), {2304})
        self.assertEqual(audit["layout_pairs_by_kind"], {"cube-cube": 576, "cube-decorated": 384,
                                                        "decorated-decorated": 192})
        self.assertFalse(audit["geometry_duplicates"])
        self.assertFalse(audit["families_in_multiple_splits"])
        self.assertGreater(audit["mixed_pairs_with_5_to_25_pct_decoration"], 300)
        self.assertEqual(audit["pair_ties"]["decorated-decorated"]["occupancy_ties"], 192)
        self.assertTrue(all(row["state_ties"] == 0 for row in audit["pair_ties"].values()))

    def test_smoke_covers_every_archetype_and_one_matched_pair(self):
        smoke = SPEC["smoke"]
        rows = [row for layout in iter_layouts()
                if layout.family in smoke["families"] and layout.seed == smoke["seed"]
                for row in layout.frames()
                if row["angle"] in smoke["angles"] and row["palette"] in smoke["palettes"]]
        self.assertEqual(Counter(row["archetype"] for row in rows),
                         {archetype: 4 for archetype in SPEC["families"]})
        self.assertEqual(Counter(row["member"] for row in rows), {0: 16, 1: 16})
        self.assertEqual(sum(row["lighting"] == "noon" for row in rows), 16)
        self.assertEqual({row["pair_kind"] for row in rows}, {"cube-decorated"})


if __name__ == "__main__":
    unittest.main()
