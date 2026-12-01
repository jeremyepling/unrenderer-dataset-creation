import unittest
from collections import Counter, deque
from itertools import product
from math import cos, floor, radians, sin, tan

import numpy as np

from training.realistic_build_recipes import COPPER, OAK, Build, _roof, iter_scenes


PARTIAL_SUFFIXES = ("_stairs", "_slab", "_fence", "_fence_gate", "_door", "_trapdoor")
PARTIAL = {"anvil", "decorated_pot", "enchanting_table", "grindstone", "lectern"}
ORNAMENT = {"allium", "azalea", "azure_bluet", "cornflower", "dandelion", "decorated_pot", "lantern", "lightning_rod",
            "pink_tulip", "poppy", "short_grass", "vine"}
NEIGHBORS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def names(cells):
    return {state.removeprefix("minecraft:").partition("[")[0] for state in cells.values()}


class RealisticBuildRecipeTests(unittest.TestCase):
    def test_thirty_distinct_scenes_have_matched_progressive_tiers(self):
        scenes = list(iter_scenes())
        self.assertEqual(Counter(s.kind for s in scenes), {"exterior": 18, "interior": 12})
        self.assertEqual(len({s.id for s in scenes}), 30)
        self.assertEqual(len({s.family for s in scenes}), 30)
        self.assertEqual([s.id for s in iter_scenes()], [s.id for s in scenes])
        for scene in scenes:
            with self.subTest(scene=scene.id):
                base, structural, decorative = (scene.scene(tier) for tier in range(3))
                self.assertEqual(scene.scene(0), base)
                self.assertEqual(scene.camera(0), scene.camera(1))
                self.assertEqual(scene.camera(1), scene.camera(2))
                self.assertEqual(scene.camera(0)["fov"], 55)
                self.assertGreater(len(scene.palette), 3)
                self.assertFalse(any(name.endswith(PARTIAL_SUFFIXES) for name in names(base)))
                self.assertFalse(names(base) & PARTIAL)
                self.assertFalse(any(name in ORNAMENT or name.startswith("potted_") or name.endswith("_leaves")
                                     for name in names(structural) | names(base)))
                self.assertTrue(any(name.endswith(PARTIAL_SUFFIXES) for name in names(structural)))
                self.assertTrue(any(name in ORNAMENT or name.startswith("potted_") for name in names(decorative)))
                self.assertGreaterEqual(len(base.items() & structural.items()) / len(base), .90)
                self.assertGreaterEqual(len(structural.items() & decorative.items()) / len(structural), .98)

    def test_interior_camera_air_has_no_route_through_the_shell(self):
        for scene in iter_scenes():
            if scene.kind != "interior":
                continue
            for tier in range(3):
                with self.subTest(scene=scene.id, tier=tier):
                    camera = scene.camera(tier)
                    eye = (floor(camera["x"]), floor(camera["feetY"] + 1.62), floor(camera["z"]))
                    cells = scene.scene(tier)
                    self.assertNotIn(eye, cells)
                    self.assertNotIn((eye[0], floor(camera["feetY"]), eye[2]), cells)
                    open_air = deque([eye])
                    visited = {eye}
                    while open_air:
                        x, y, z = open_air.popleft()
                        self.assertTrue(0 < x < 20 and 0 < y < 12 and 0 < z < 20,
                                        f"Camera air has a route to the outside at {(x, y, z)}")
                        for dx, dy, dz in NEIGHBORS:
                            neighbor = (x + dx, y + dy, z + dz)
                            if neighbor not in visited and neighbor not in cells:
                                open_air.append(neighbor)
                                visited.add(neighbor)

    def test_complete_exterior_fits_inside_matched_camera(self):
        corners = np.array(list(product((0, 1), repeat=3)))
        for scene in iter_scenes():
            if scene.kind != "exterior":
                continue
            with self.subTest(scene=scene.id):
                camera = scene.camera(0)
                yaw, pitch = radians(camera["yaw"]), radians(camera["pitch"])
                direction = np.array([-sin(yaw) * cos(pitch), -sin(pitch), cos(yaw) * cos(pitch)])
                lateral = np.array([cos(yaw), 0, sin(yaw)])
                up = np.cross(direction, lateral)
                cells = {point for tier in range(3) for point in scene.scene(tier) if point[1] > 0}
                vertices = np.array(list(cells))[:, None, :] + corners
                eye = np.array([camera["x"], camera["feetY"] + 1.62, camera["z"]])
                offsets = vertices.reshape((-1, 3)) - eye
                depths = offsets @ direction
                self.assertGreater(depths.min(), 0)
                relative = (offsets @ np.stack([lateral, up]).T) / depths[:, None]
                slopes = tan(radians(camera["fov"] / 2)) * np.array([1440 / 900, 1])
                self.assertTrue((abs(relative) < .82 * slopes).all())

    def test_pitched_roof_risers_have_full_backing(self):
        for style, axis, tier in product(("gable", "gambrel", "hip", "lean", "pagoda"), ("x", "z"), range(3)):
            with self.subTest(style=style, axis=axis, tier=tier):
                roof = Build()
                _roof(roof, 0, 11, 0, 12, 5, OAK, tier, style, axis=axis)
                heights = {(x, z): max(y for xx, y, zz in roof if (xx, zz) == (x, z))
                           for x in range(-1, 13) for z in range(-1, 14)}
                for (x, z), height in heights.items():
                    for side in ((x - 1, z), (x + 1, z), (x, z - 1), (x, z + 1)):
                        if heights.get(side, height) < height:
                            self.assertEqual(roof[x, height - 1, z], f"minecraft:{OAK.roof}")

    def test_pitched_roof_slab_trim_touches_its_backing(self):
        for (style, profile), axis, tier in product((("lean", OAK), ("pagoda", OAK), ("gable", COPPER)),
                                                   ("x", "z"), (1, 2)):
            with self.subTest(style=style, axis=axis, tier=tier):
                roof = Build()
                _roof(roof, 0, 11, 0, 12, 5, profile, tier, style, axis=axis)
                trim = {position: state for position, state in roof.items() if "_slab" in state}
                self.assertTrue(trim)
                if style != "pagoda":
                    self.assertTrue(any(y > 5 for _, y, _ in trim))
                for (x, y, z), state in trim.items():
                    self.assertIn("type=bottom", state)
                    if y > 5:
                        self.assertEqual(roof[x, y - 1, z], f"minecraft:{profile.roof}")

    def test_greenhouse_has_a_shallow_supported_roof_and_center_aisle(self):
        greenhouse = next(scene for scene in iter_scenes() if scene.id == "timber-glass-greenhouse-v2")
        for tier in range(3):
            with self.subTest(tier=tier):
                cells = greenhouse.scene(tier)
                for z in range(15):
                    self.assertEqual(cells[0, 5, z], "minecraft:stripped_oak_log[axis=z]")
                    self.assertEqual(cells[5, 7, z], "minecraft:stripped_oak_log[axis=z]")
                    self.assertEqual(cells[10, 5, z], "minecraft:stripped_oak_log[axis=z]")
                    panel = "minecraft:stripped_oak_log[axis=x]" if z in (0, 5, 10, 14) else "minecraft:glass"
                    for x, roof_y in ((1, 6), (2, 6), (3, 6), (4, 7), (6, 7), (7, 6), (8, 6), (9, 6)):
                        self.assertEqual(cells[x, roof_y, z], panel)
                        if x in (1, 4, 6, 9):
                            self.assertEqual(cells[x, roof_y - 1, z], panel)
                for z in range(1, 13):
                    self.assertEqual(cells[5, 0, z], "minecraft:smooth_stone")
                    self.assertNotIn((5, 1, z), cells)
                    self.assertNotIn((5, 2, z), cells)
                if tier:
                    self.assertIn("oak_door", cells[5, 1, 0])
                    self.assertIn("oak_door", cells[5, 2, 0])
                else:
                    self.assertNotIn((5, 1, 0), cells)
                    self.assertNotIn((5, 2, 0), cells)

    def test_tabletops_and_mounted_ornaments_have_visual_support(self):
        scenes = {scene.id: scene for scene in iter_scenes()}
        kitchen = scenes["farmhouse-kitchen"].scene(1)
        for x in (5, 7):
            self.assertEqual(kitchen[x, 1, 5], "minecraft:oak_fence")
            self.assertEqual(kitchen[x, 2, 5], "minecraft:oak_slab[type=bottom,waterlogged=false]")

        for scene in scenes.values():
            cells = scene.scene(2)
            for (x, y, z), state in cells.items():
                if state not in ("minecraft:lantern[hanging=true,waterlogged=false]",
                                 "minecraft:lantern[hanging=false,waterlogged=false]",
                                 "minecraft:decorated_pot") and not state.startswith("minecraft:potted_"):
                    continue
                with self.subTest(scene=scene.id, point=(x, y, z), state=state):
                    hanging = "hanging=true" in state
                    support = cells[x, y + (1 if hanging else -1), z]
                    if "_slab" in support:
                        recessed = "type=top" if hanging else "type=bottom"
                        self.assertNotIn(recessed, support)


if __name__ == "__main__":
    unittest.main()
