"""Authored matched structures for the private native realistic-build pilot.

Coordinates are local block coordinates. The floor or terrain block is at y=0.
The three cameras share exactly the same pose so details can be compared directly.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import atan2, degrees, hypot

from training.front_layouts import camera as fit_camera


Position = tuple[int, int, int]
State = dict[Position, str]


class Build(dict[Position, str]):
    def place(self, x: int, y: int, z: int, state: str) -> None:
        self[x, y, z] = f"minecraft:{state}"

    def box(self, start: Position, end: Position, state: str) -> None:
        x0, y0, z0 = start
        x1, y1, z1 = end
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                for z in range(z0, z1 + 1):
                    self.place(x, y, z, state)

    def clear(self, start: Position, end: Position) -> None:
        x0, y0, z0 = start
        x1, y1, z1 = end
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                for z in range(z0, z1 + 1):
                    self.pop((x, y, z), None)


@dataclass(frozen=True)
class Materials:
    stone: str
    patches: tuple[str, str]
    wall: str
    beam: str
    wood: str
    roof: str
    roof_trim: str
    joinery: str
    ground: str

    def palette(self) -> tuple[str, ...]:
        blocks = (self.stone, *self.patches, self.wall, self.beam, self.wood,
                  self.roof, self.ground)
        return tuple(f"minecraft:{block.split('[')[0]}" for block in dict.fromkeys(blocks))


OAK = Materials("cobblestone", ("mossy_cobblestone", "stone"), "oak_planks",
                "oak_log[axis=y]", "stripped_oak_wood", "spruce_planks", "spruce", "oak", "grass_block")
FOREST = Materials("stone_bricks", ("cobblestone", "mossy_stone_bricks"), "spruce_planks",
                   "spruce_log[axis=y]", "stripped_spruce_log", "dark_oak_planks", "dark_oak", "spruce", "podzol")
LIME = Materials("sandstone", ("cut_sandstone", "smooth_sandstone"), "smooth_sandstone",
                 "stripped_oak_log[axis=y]", "oak_planks", "terracotta", "brick", "oak", "sandstone")
SMITH = Materials("cobbled_deepslate", ("polished_blackstone_bricks", "deepslate_bricks"),
                  "tuff_bricks", "dark_oak_log[axis=y]", "spruce_planks", "deepslate_tiles",
                  "deepslate_tile", "dark_oak", "grass_block")
BRICK = Materials("bricks", ("granite", "polished_granite"), "bricks",
                  "stripped_dark_oak_log[axis=y]", "oak_planks", "dark_oak_planks", "dark_oak", "dark_oak", "grass_block")
WHITE = Materials("smooth_stone", ("polished_andesite", "stone"), "white_concrete",
                  "polished_deepslate", "stripped_birch_wood", "smooth_quartz", "smooth_quartz", "birch", "grass_block")
JAPANESE = Materials("stone_bricks", ("andesite", "cracked_stone_bricks"), "white_terracotta",
                    "dark_oak_log[axis=y]", "stripped_spruce_wood", "deepslate_tiles",
                    "deepslate_tile", "dark_oak", "grass_block")
COPPER = Materials("stone_bricks", ("tuff_bricks", "polished_andesite"), "glass",
                   "waxed_weathered_copper", "spruce_planks", "glass", "waxed_weathered_cut_copper",
                   "spruce", "grass_block")
GREENHOUSE = Materials("stone_bricks", ("andesite", "mossy_stone_bricks"), "glass",
                       "stripped_oak_log[axis=y]", "oak_planks", "glass", "oak", "oak", "grass_block")
MUD = Materials("mud_bricks", ("packed_mud", "brown_terracotta"), "yellow_terracotta",
                "mangrove_log[axis=y]", "mangrove_planks", "mangrove_planks", "mangrove", "mangrove", "grass_block")
CHERRY = Materials("tuff_bricks", ("polished_tuff", "andesite"), "stripped_cherry_wood",
                   "cherry_log[axis=y]", "cherry_planks", "dark_oak_planks", "dark_oak", "cherry", "grass_block")


@dataclass(frozen=True)
class Scene:
    id: str
    title: str
    kind: str
    family: str
    palette: tuple[str, ...]
    _build: Callable[[int], State]
    _eye: tuple[float, float, float]
    _target: tuple[float, float, float]
    _fov: int

    def scene(self, tier: int) -> State:
        _validate_tier(tier)
        return self._build(tier)

    def camera(self, tier: int) -> dict[str, float]:
        _validate_tier(tier)
        x, feet, z = self._eye
        dx, dy, dz = (self._target[0] - x, self._target[1] - feet - 1.62,
                      self._target[2] - z)
        return {"x": x, "feetY": feet, "z": z,
                "yaw": degrees(atan2(-dx, dz)),
                "pitch": degrees(atan2(-dy, hypot(dx, dz))), "fov": self._fov}


def _validate_tier(tier: int) -> None:
    if tier not in (0, 1, 2):
        raise ValueError(f"Unexpected realistic build tier {tier!r}")


def _stairs(material: str, facing: str, half: str = "bottom") -> str:
    return f"{material}_stairs[facing={facing},half={half},shape=straight,waterlogged=false]"


def _slab(material: str, variant: str = "bottom") -> str:
    return f"{material}_slab[type={variant},waterlogged=false]"


def _trapdoor(material: str, facing: str, *, opened: bool = False) -> str:
    return (f"{material}_trapdoor[facing={facing},half=bottom,open={str(opened).lower()},"
            "powered=false,waterlogged=false]")


def _door(build: Build, x: int, y: int, z: int, material: str, facing: str = "north") -> None:
    for level, half in enumerate(("lower", "upper")):
        build.place(x, y + level, z,
                    f"{material}_door[facing={facing},half={half},hinge=left,open=false,powered=false]")


def _stone(build: Build, x: int, y: int, z: int, profile: Materials,
           across: int, length: int) -> None:
    # Held-together clusters at the foot of the wall and at the butt joints.
    state = profile.stone
    if y <= 1 and across % 9 in (2, 3, 4):
        state = profile.patches[0]
    if y >= 2 and (across <= 2 or length - across <= 2):
        state = profile.patches[1]
    build.place(x, y, z, state)


def _roof(build: Build, x0: int, x1: int, z0: int, z1: int, base: int, p: Materials,
          tier: int, style: str, *, axis: str = "x") -> None:
    if style == "flat":
        build.box((x0 - 1, base, z0 - 1), (x1 + 1, base, z1 + 1), p.roof)
        if tier:
            for x in range(x0 - 1, x1 + 2):
                for z in (z0 - 1, z1 + 1):
                    build.place(x, base, z, _slab(p.roof_trim, "top"))
            for z in range(z0, z1 + 1):
                for x in (x0 - 1, x1 + 1):
                    build.place(x, base, z, _slab(p.roof_trim, "top"))
        return
    if axis == "z":
        start, end, span0, span1 = x0, x1, z0, z1
        directions = ("east", "west")
    else:
        start, end, span0, span1 = z0, z1, x0, x1
        directions = ("south", "north")
    for row in range(start - 1, end + 2):
        left, right = row - start + 1, end + 1 - row
        offset = min(left, right)
        for col in range(span0 - 1, span1 + 2):
            cap = min(col - span0 + 1, span1 + 1 - col)
            rise = offset
            if style in ("hip", "pagoda"):
                rise = min(offset, cap)
            if style in ("lean", "gambrel", "pagoda"):
                rise = (row - start + 1) // 2 if style == "lean" else (rise + min(rise, 2)) // 2
            y = base + rise
            x, z = (row, col) if axis == "z" else (col, row)
            if x0 <= x <= x1 and z0 <= z <= z1:
                on_wall = x in (x0, x1) or z in (z0, z1)
                if on_wall:
                    build.box((x, base, z), (x, y - 1, z), p.wall)
            if y > base:
                # A lower row meets a full block at the riser. Stair and slab
                # trim may only occupy half the course above that backing.
                build.place(x, y - 1, z, p.roof)
            build.place(x, y, z, p.roof)
            if tier:
                if style == "lean" or style == "pagoda" or p.roof == "glass":
                    if row in (start - 1, end + 1) or col in (span0 - 1, span1 + 1):
                        build.place(x, y, z, _slab(p.roof_trim))
                elif left != right:
                    facing = directions[int(left > right)]
                    if style == "hip" and cap < offset:
                        facing = ("east" if col < (span0 + span1) / 2 else "west") if axis == "x" else (
                            "south" if col < (span0 + span1) / 2 else "north")
                    build.place(x, y, z, _stairs(p.roof_trim, facing))


def _hall(build: Build, x0: int, x1: int, z0: int, z1: int, bottom: int, eave: int,
          p: Materials, tier: int, roof: str, *, axis: str = "x", footing: int = 2,
          posts: tuple[int, ...] = (), door: int | None = None,
          windows: tuple[int, ...] = ()) -> None:
    build.box((x0, bottom, z0), (x1, bottom, z1), p.wood)
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            if x not in (x0, x1) and z not in (z0, z1):
                continue
            for y in range(bottom + 1, eave):
                across, length = (x - x0, x1 - x0) if z in (z0, z1) else (z - z0, z1 - z0)
                if y <= bottom + footing or p.wall == p.stone:
                    if bottom == 0:
                        _stone(build, x, y, z, p, across, length)
                    else:
                        build.place(x, y, z, p.stone)
                else:
                    build.place(x, y, z, p.wall)
    for x, z in ((x0, z0), (x0, z1), (x1, z0), (x1, z1), *((x, z0) for x in posts)):
        build.box((x, bottom + 1, z), (x, eave - 1, z), p.beam)
    for x in windows:
        build.box((x, bottom + 2, z0), (x + 1, min(eave - 2, bottom + 3), z0), "glass")
        if tier:
            build.box((x, bottom + 1, z0 - 1), (x + 1, bottom + 1, z0 - 1), _slab(p.joinery, "top"))
    if z1 - z0 > 4:
        for z in range(z0 + 3, z1 - 1, 4):
            build.box((x1, bottom + 2, z), (x1, min(eave - 2, bottom + 3), z + 1), "glass")
    if door is not None:
        build.clear((door, bottom + 1, z0), (door, bottom + 2, z0))
        if tier:
            _door(build, door, bottom + 1, z0, p.joinery)
    _roof(build, x0, x1, z0, z1, eave, p, tier, roof, axis=axis)


def _terrain(build: Build, w: int, d: int, p: Materials, path: int) -> None:
    for x in range(-7, w + 8):
        for z in range(-8, d + 8):
            if (x in (-7, w + 7) and z in (-8, -7, d + 6, d + 7)) or (
                    x in (-6, w + 6) and z in (-8, d + 7)):
                continue
            build.place(x, -1, z, "dirt")
            ground = p.ground
            if -8 <= z <= -1 and abs(path + (z < -4) - x) <= 1:
                ground = "gravel" if p.ground == "podzol" else "packed_mud"
            build.place(x, 0, z, ground)
    build.box((0, -2, 0), (w, -1, d), p.stone)


def _outside_details(build: Build, p: Materials, w: int, d: int, path: int, tier: int) -> None:
    # A doorstep, one street-side boundary and mixed foreground fixtures.
    if tier:
        build.place(path, 0, -1, _stairs(p.joinery, "south"))
        fence = f"{p.joinery}_fence"
        length = min(w - 1, path + 5)
        for x in range(path + 2, length + 1):
            build.place(x, 1, -4, fence)
        build.place(length + 1, 1, -4, f"{p.joinery}_fence_gate[facing=north,open=false]")
        for z in (-3, -2):
            build.place(length + 2, 1, z, fence)
        build.place(path - 2, 1, -2, _trapdoor(p.joinery, "north"))
    if tier == 2:
        flowers = ("dandelion", "poppy", "azure_bluet", "cornflower")
        for i, (x, z) in enumerate(((path - 3, -4), (path - 4, -3), (path + 4, -2),
                                     (w + 2, 2), (w + 3, 3), (w + 2, d - 2))):
            build.place(x, 0, z, "moss_block")
            build.place(x, 1, z, flowers[i % len(flowers)])
        for x, z in ((path - 2, -5), (path + 4, -5), (w + 1, 3), (w + 2, 4), (w + 2, 5)):
            if build.get((x, 0, z)) == "minecraft:grass_block" and (x, 1, z) not in build:
                build.place(x, 1, z, "short_grass")
        build.place(path - 3, 1, -2, p.stone)
        build.place(path - 3, 2, -2, "lantern[hanging=false,waterlogged=false]")
        if p.ground == "grass_block" and p not in (WHITE, LIME):
            for z in range(d - 1, max(-1, d - 6), -1):
                if all((w, y, z) in build and "glass" not in build[w, y, z] for y in (2, 3)):
                    for y in (2, 3):
                        build.place(w + 1, y, z, "vine[west=true]")
                    break
        top_y, top_x, top_z = max((y, x, z) for x, y, z in build if x <= w and z >= 0)
        if "_stairs" not in build[top_x, top_y, top_z] and "_slab" not in build[top_x, top_y, top_z]:
            build.place(top_x, top_y + 1, top_z, "lightning_rod[facing=up,waterlogged=false]")


def _chimney(b: Build, x: int, y: int, z: int, height: int, tier: int, stone: str = "bricks") -> None:
    b.box((x, y, z), (x + 1, height, z + 1), stone)
    b.place(x + 1, height - 2, z, "cracked_stone_bricks" if stone == "stone_bricks" else stone)
    if tier:
        cap = "stone_brick" if stone == "stone_bricks" else "brick"
        b.box((x, height + 1, z), (x + 1, height + 1, z + 1), _slab(cap))


def _shutters(b: Build, xs: tuple[int, ...], y: int, z: int, material: str) -> None:
    for x in xs:
        b.place(x, y, z, _trapdoor(material, "south", opened=True))
        b.place(x, y + 1, z, _trapdoor(material, "south", opened=True))


def _oak_cottage(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 12, 0, 10, 0, 5, p, tier, "gable", posts=(4, 8), door=6, windows=(1, 9))
    _hall(b, 8, 12, 7, 13, 0, 4, p, tier, "lean", axis="z", footing=1)
    _chimney(b, 9, 3, 6, 11, tier)
    b.box((0, 0, -1), (12, 0, -1), "cobblestone")
    if tier:
        _shutters(b, (0, 3, 8, 11), 2, -1, "oak")
        b.box((4, 3, -2), (8, 3, -1), _slab("spruce", "top"))
        b.place(5, 2, -1, "oak_fence")
    if tier == 2:
        b.place(2, 2, -1, "potted_poppy")
        b.place(10, 2, -1, "potted_dandelion")


def _cabin(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 11, 0, 9, 1, 6, p, tier, "gable", axis="z", footing=0,
          posts=(3, 8), door=5, windows=(1, 7))
    for x in (0, 3, 8, 11):
        b.box((x, 1, -3), (x, 5, -3), p.beam)
    b.box((0, 1, -3), (11, 1, 0), "spruce_planks")
    b.box((0, 5, -3), (11, 5, -1), p.roof)
    b.box((5, 1, -4), (6, 1, -4), "spruce_planks")
    if tier:
        b.box((5, 1, -4), (6, 1, -4), _stairs("spruce", "south"))
        for x in (1, 2, 3, 7, 8, 9, 10):
            b.place(x, 2, -3, "spruce_fence")
    _chimney(b, 9, 5, 6, 10, tier, "stone_bricks")


def _market(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 1, 12, 0, 10, 0, 5, p, tier, "flat", door=3, windows=(6, 9))
    _hall(b, 0, 13, -1, 10, 5, 10, p, tier, "gable", footing=0,
          posts=(4, 8), windows=(1, 5, 10))
    for x in range(0, 14):
        b.place(x, 5, -2, "red_terracotta" if x % 4 < 2 else "white_terracotta")
    b.box((6, 1, -1), (11, 1, -1), "barrel[facing=up,open=false]")
    b.place(7, 1, -1, "loom[facing=north]")
    b.place(10, 1, -1, "cartography_table")
    if tier:
        _shutters(b, (1, 8, 12), 2, -1, "dark_oak")
        for x in range(0, 14):
            color = "brick" if x % 4 < 2 else "smooth_quartz"
            b.place(x, 5, -3, _slab(color, "top"))


def _smithy(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 10, 0, 11, 0, 6, p, tier, "gable", axis="z", footing=4, door=4, windows=(7,))
    _hall(b, 10, 15, 3, 10, 0, 4, p, tier, "lean", footing=1)
    b.clear((11, 1, 3), (14, 3, 3))
    b.box((11, 1, 5), (14, 1, 5), "polished_blackstone_bricks")
    b.place(12, 1, 4, "smithing_table")
    b.place(13, 1, 5, "blast_furnace[facing=north,lit=false]")
    b.place(14, 1, 5, "furnace[facing=west,lit=false]")
    b.box((12, 2, 5), (14, 2, 5), "deepslate_tiles")
    _chimney(b, 6, 4, 8, 12, tier, "stone_bricks")
    if tier:
        b.place(11, 1, 4, _slab("polished_blackstone"))
        b.place(14, 1, 4, "anvil[facing=east]")
    if tier == 2:
        b.place(13, 3, 3, "lantern[hanging=true,waterlogged=false]")


def _modern(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 15, 1, 10, 0, 5, p, tier, "flat", footing=1, door=7)
    _hall(b, 7, 16, 1, 9, 5, 10, p, tier, "flat", footing=0)
    b.box((1, 1, 1), (5, 4, 1), "glass")
    b.box((9, 6, 1), (15, 8, 1), "glass")
    b.box((16, 6, 3), (16, 8, 7), "glass")
    b.box((4, 0, 0), (16, 0, -1), "smooth_stone")
    b.box((14, 1, -2), (17, 1, -1), "white_concrete")
    b.box((0, 5, -1), (6, 5, 0), "smooth_quartz")
    if tier:
        b.box((0, 5, -1), (6, 5, -1), _slab("smooth_quartz", "top"))
        b.box((14, 1, -2), (17, 1, -2), _slab("smooth_quartz"))
    if tier == 2:
        b.place(16, 2, -1, "potted_bamboo")


def _japanese(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 14, 0, 12, 0, 5, p, tier, "pagoda", footing=1,
          posts=(4, 10), door=7, windows=(1, 11))
    _hall(b, 3, 11, 3, 9, 7, 11, p, tier, "pagoda", footing=0, posts=(7,), windows=(4, 8))
    b.box((0, 0, -2), (14, 0, 0), "polished_andesite")
    for x in (1, 13):
        b.box((x, 1, -5), (x, 3, -5), "dark_oak_log[axis=y]")
    b.box((1, 4, -5), (13, 4, -5), "stripped_dark_oak_log[axis=x]")
    b.box((0, 5, -5), (14, 5, -5), "deepslate_tiles")
    if tier:
        b.box((0, 5, -5), (14, 5, -5), _slab("deepslate_tile", "top"))
        b.box((5, 0, -3), (9, 0, -3), _stairs("stone_brick", "south"))
    if tier == 2:
        b.place(2, 3, -5, "lantern[hanging=true,waterlogged=false]")
        b.place(12, 3, -5, "lantern[hanging=true,waterlogged=false]")


def _barn(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 14, 0, 13, 0, 6, p, tier, "gambrel", axis="z", footing=1, posts=(3, 11), windows=(1, 12))
    b.box((4, 1, 0), (10, 4, 0), "stripped_spruce_wood")
    b.clear((6, 1, 0), (8, 3, 0))
    b.box((11, 0, 8), (16, 0, 13), "packed_mud")
    b.box((12, 1, -2), (14, 1, -2), "hay_block[axis=x]")
    b.box((14, 2, -2), (14, 2, -2), "hay_block[axis=y]")
    for x in range(5, 10):
        b.place(x, 7, 0, "stripped_oak_log[axis=x]")
    if tier:
        for x in (6, 8):
            b.place(x, 1, 0, "oak_fence_gate[facing=north,open=false]")
        for z in range(8, 14):
            b.place(16, 1, z, "oak_fence")
    if tier == 2:
        b.place(7, 6, 0, "lantern[hanging=true,waterlogged=false]")


def _warehouse(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 15, 1, 11, 0, 6, p, tier, "lean", axis="z", footing=5, posts=(4, 10),
          door=7, windows=(1, 12))
    b.clear((5, 1, 1), (9, 3, 1))
    b.box((4, 4, 0), (10, 4, 1), "stripped_dark_oak_log[axis=x]")
    b.box((1, 1, -3), (3, 1, -3), "barrel[facing=up,open=false]")
    b.place(2, 2, -3, "barrel[facing=north,open=false]")
    b.box((11, 0, -2), (16, 0, 0), "oak_planks")
    b.box((13, 1, -1), (15, 1, 0), "barrel[facing=north,open=false]")
    if tier:
        b.box((5, 4, -1), (9, 4, -1), _slab("dark_oak", "top"))
        for x in (5, 6, 8, 9):
            b.place(x, 1, 1, "dark_oak_fence_gate[facing=north,open=false]")
    if tier == 2:
        b.place(7, 3, 0, "lantern[hanging=true,waterlogged=false]")


def _greenhouse(b: Build, p: Materials, tier: int) -> None:
    rafters = (0, 5, 10, 14)
    across = "stripped_oak_log[axis=x]"
    along = "stripped_oak_log[axis=z]"
    b.box((0, 0, 0), (10, 0, 14), "polished_andesite")
    b.box((4, 0, -2), (6, 0, 14), "smooth_stone")
    for x in (0, 10):
        b.box((x, 2, 1), (x, 4, 13), p.wall)
        for z in range(15):
            _stone(b, x, 1, z, p, z, 14)
        for z in rafters:
            b.box((x, 2, z), (x, 4, z), p.beam)
    for z in (0, 14):
        b.box((1, 2, z), (9, 4, z), p.wall)
        for x in range(1, 10):
            _stone(b, x, 1, z, p, x, 10)
    for x in (4, 6):
        b.box((x, 1, 0), (x, 3, 0), p.beam)
    b.box((4, 4, 0), (6, 4, 0), across)
    b.clear((5, 1, 0), (5, 2, 0))

    # Glazing rises twice toward the ridge. The lower blocks at each change of
    # height close the riser, and the end gables are glazed beneath the rafters.
    for x in range(-1, 12):
        roof_y = 5 + (min(x + 1, 11 - x) + 1) // 3
        for z in range(15):
            if x in (-1, 11):
                b.place(x, roof_y, z, _slab(p.roof_trim) if tier else p.wood)
                continue
            timber = along if x in (0, 5, 10) else across if z in rafters else None
            b.place(x, roof_y, z, timber or p.roof)
            if z in (0, 14):
                b.box((x, 5, z), (x, roof_y - 1, z), p.wall)
            if x in (1, 4, 6, 9):
                b.place(x, roof_y - 1, z, timber or p.roof)
    for z in (5, 10):
        b.box((1, 4, z), (9, 4, z), across)

    for x in (1, 7):
        edging = _slab(p.joinery, "top") if tier else p.wood
        b.box((x, 1, 3), (x + 2, 1, 12), edging)
        b.box((x + 1, 1, 4), (x + 1, 1, 11), "moss_block")
    b.place(4, 1, 13, "barrel[facing=up,open=false]")
    b.place(5, 1, 13, "crafting_table")
    b.place(6, 1, 13, "barrel[facing=up,open=false]")
    b.place(11, 1, 2, "barrel[facing=up,open=false]")

    if tier:
        _door(b, 5, 1, 0, p.joinery)
        b.box((4, 4, -1), (6, 4, -1), _slab(p.joinery))
        for x in (1, 3):
            b.place(x, 1, -2, "stone_bricks")
        b.box((1, 2, -2), (3, 2, -2), _slab(p.joinery))
        b.place(11, 2, 2, _trapdoor(p.joinery, "east"))
    if tier == 2:
        for x, flowers in ((2, ("dandelion", "pink_tulip", "poppy")),
                           (8, ("allium", "azure_bluet", "pink_tulip"))):
            for z, plant in zip((4, 6, 8), flowers):
                b.place(x, 2, z, plant)
            b.place(x, 2, 10, "azalea")
            b.place(x, 2, 11, "flowering_azalea_leaves[persistent=true]")
        for x in (4, 6):
            b.place(x, 3, -1, "lantern[hanging=true,waterlogged=false]")
        b.place(4, 2, 13, "potted_fern")
        b.place(6, 2, 13, "potted_azure_bluet")
        for x, z in ((-2, 2), (-1, -2), (8, -2), (11, -1), (12, 5)):
            b.place(x, 1, z, "short_grass")


def _bridge(b: Build, p: Materials, tier: int) -> None:
    for x in range(1, 16):
        for z in range(4, 11):
            b.place(x, -2, z, "gravel")
            b.place(x, -1, z, "blue_terracotta")
            b.place(x, 0, z, "blue_stained_glass")
    for z in range(0, 15):
        rise = 1 + min(z, 14 - z, 4) // 2
        b.box((6, rise, z), (10, rise, z), "stone_bricks")
        for x in (6, 10):
            b.box((x, rise, z), (x, rise + 1, z), "stone_bricks")
            if tier:
                b.place(x, rise + 1, z, "spruce_fence")
        if tier and z in (0, 2, 4, 10, 12, 14):
            for x in (7, 8, 9):
                b.place(x, rise, z, _stairs("stone_brick", "south" if z < 7 else "north"))
    for x in (6, 10):
        for z in (3, 11):
            b.box((x, 0, z), (x, 2, z), "mossy_stone_bricks")
    _roof(b, 6, 10, 5, 9, 8, p, tier, "gable", axis="z")
    for x in (6, 10):
        for z in (5, 9):
            b.box((x, 3, z), (x, 7, z), p.beam)
    if tier == 2:
        for x in (4, 12):
            b.place(x, 1, 3, "grass_block")
            b.place(x, 2, 3, "poppy")


def _mill(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 2, 10, 2, 10, 0, 8, p, tier, "hip", footing=6, door=5, windows=(7,))
    _hall(b, 0, 5, 7, 13, 0, 4, p, tier, "gable", footing=1)
    b.box((10, 4, 5), (13, 4, 5), "stripped_spruce_log[axis=x]")
    for y, z in ((1, 4), (1, 5), (1, 6), (2, 3), (2, 7), (3, 2), (3, 8),
                 (4, 2), (4, 8), (5, 2), (5, 8), (6, 3), (6, 7), (7, 4), (7, 5), (7, 6)):
        b.place(12, y, z, "spruce_log[axis=z]")
        if tier:
            b.place(13, y, z, _slab("spruce", "top"))
    b.box((12, 2, 5), (12, 6, 5), "stripped_spruce_log[axis=y]")
    b.box((12, 4, 3), (12, 4, 7), "stripped_spruce_log[axis=z]")
    b.box((11, 0, 2), (14, 0, 8), "stone_bricks")


def _sandstone(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 11, 0, 11, 0, 6, p, tier, "flat", footing=4, door=4, windows=(1, 7))
    _hall(b, 9, 14, 5, 11, 5, 10, p, tier, "flat", footing=1, windows=(11,))
    b.box((1, 1, -3), (1, 4, -3), "cut_sandstone")
    b.box((7, 1, -3), (7, 4, -3), "cut_sandstone")
    b.box((0, 5, -4), (8, 5, 0), "smooth_sandstone")
    b.box((0, 0, -3), (8, 0, -1), "terracotta")
    for x in range(1, 13, 3):
        b.place(x, 7, -1, "cut_sandstone")
    if tier:
        b.box((0, 5, -4), (8, 5, -4), _slab("smooth_sandstone", "top"))
        b.box((2, 0, -4), (6, 0, -4), _stairs("smooth_sandstone", "south"))
    if tier == 2:
        for x in (2, 6):
            b.place(x, 4, -3, "lantern[hanging=true,waterlogged=false]")


def _row_house(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 7, 0, 10, 0, 8, p, tier, "gable", axis="z", footing=6, door=2, windows=(4,))
    _hall(b, 8, 15, 1, 11, 0, 6, p, tier, "gambrel", axis="z", footing=5, door=11, windows=(13,))
    for x in (1, 4):
        b.box((x, 5, 0), (x + 1, 6, 0), "glass")
        if tier:
            b.box((x, 4, -1), (x + 1, 4, -1), _slab("brick", "top"))
    _chimney(b, 5, 6, 6, 12, tier)
    _chimney(b, 13, 4, 7, 10, tier)
    b.box((0, 0, -2), (15, 0, 0), "polished_granite")


def _watchtower(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 2, 9, 2, 9, 0, 10, p, tier, "flat", footing=9, door=6)
    _hall(b, 1, 10, 1, 10, 9, 13, p, tier, "hip", footing=0,
          posts=(4, 7), windows=(2, 8))
    _hall(b, 9, 14, 6, 12, 0, 4, p, tier, "lean", footing=2)
    for y in (3, 6):
        b.place(5, y, 2, "glass")
        b.place(9, y, 5, "glass")
    b.box((4, 0, 0), (8, 0, 1), "stone_bricks")
    if tier:
        for x in (1, 4, 7, 10):
            b.place(x, 8, 1, _stairs("stone_brick", "south", "top"))
        b.box((3, 1, 0), (3, 1, 3), "spruce_fence")


def _inn(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 15, 0, 9, 0, 7, p, tier, "hip", footing=3, posts=(4, 10), door=7, windows=(1, 11))
    _hall(b, 11, 16, 7, 14, 0, 5, p, tier, "lean", axis="z", footing=2)
    b.box((0, 1, -4), (14, 1, -1), "dark_oak_planks")
    for x in (0, 5, 10, 14):
        b.box((x, 2, -4), (x, 5, -4), p.beam)
    b.box((0, 5, -4), (14, 5, -1), "dark_oak_planks")
    for x in (2, 11):
        b.place(x, 2, -3, "barrel[facing=up,open=false]")
    if tier:
        b.box((0, 5, -5), (14, 5, -5), _slab("dark_oak", "top"))
        for x in (1, 2, 3, 11, 12, 13):
            b.place(x, 2, -4, "dark_oak_fence")
        b.box((5, 1, -5), (9, 1, -5), _stairs("dark_oak", "south"))


def _raised_house(b: Build, p: Materials, tier: int) -> None:
    for x in (1, 5, 10):
        for z in (1, 7, 11):
            b.box((x, 0, z), (x, 3, z), p.beam)
    _hall(b, 0, 11, 0, 11, 3, 8, p, tier, "gable", footing=1, door=6, windows=(2, 8))
    b.box((1, 3, -2), (10, 3, -1), "mangrove_planks")
    for z, y in ((-5, 1), (-4, 2), (-3, 3)):
        b.box((5, 1, z), (7, y, z), "mud_bricks")
        if tier:
            b.box((5, y, z), (7, y, z), _stairs("mangrove", "south"))
    if tier:
        for x in (1, 2, 3, 4, 8, 9, 10):
            b.place(x, 4, -2, "mangrove_fence")
        b.box((1, 3, -3), (4, 3, -3), _slab("mangrove", "top"))
    if tier == 2:
        b.place(2, 4, -1, "potted_mangrove_propagule")


def _teahouse(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 12, 0, 10, 0, 5, p, tier, "hip", footing=1, posts=(4, 8), door=6, windows=(1, 9))
    _hall(b, 10, 15, 4, 12, 0, 4, p, tier, "pagoda", footing=1, door=12)
    b.box((1, 1, -2), (11, 1, -1), "cherry_planks")
    b.box((5, 1, -3), (7, 1, -3), "polished_tuff")
    b.box((14, 0, -4), (16, 0, -2), "polished_tuff")
    b.place(15, 1, -3, "decorated_pot" if tier == 2 else "terracotta")
    if tier:
        b.box((5, 1, -3), (7, 1, -3), _stairs("polished_tuff", "south"))
        for x in (1, 2, 3, 4, 8, 9, 10, 11):
            b.place(x, 2, -2, "cherry_fence")
    if tier == 2:
        b.place(14, 1, -3, "potted_cherry_sapling")
        b.place(1, 2, -1, "lantern[hanging=false,waterlogged=false]")


def _stables(b: Build, p: Materials, tier: int) -> None:
    _hall(b, 0, 15, 0, 9, 0, 5, p, tier, "lean", footing=1, posts=(5, 10))
    for x in (2, 7, 12):
        b.clear((x - 1, 1, 0), (x + 1, 3, 0))
        b.box((x - 1, 1, 4), (x + 1, 1, 5), "hay_block[axis=y]")
        b.place(x, 1, -2, "barrel[facing=up,open=false]")
        if tier:
            b.place(x - 1, 1, 0, "spruce_fence")
            b.place(x, 1, 0, "spruce_fence_gate[facing=north,open=false]")
            b.place(x + 1, 1, 0, "spruce_fence")
        if tier == 2:
            b.place(x, 3, 0, "lantern[hanging=true,waterlogged=false]")
    for x in (5, 10):
        b.box((x, 1, 1), (x, 1, 7), p.beam)
        if tier:
            b.box((x, 2, 1), (x, 2, 7), "spruce_fence")
    b.box((1, 0, -3), (14, 0, -1), "packed_mud")


def _exterior(scene_id: str, title: str, family: str, p: Materials, w: int, d: int, door: int,
              decorate: Callable[[Build, Materials, int], None], *, elevation: float = 5.5,
              distance: float = 17, side: float = 0.41, target_y: float = 4.4, yard_details: bool = True) -> Scene:
    def make(tier: int) -> State:
        build = Build()
        _terrain(build, w, d, p, door)
        decorate(build, p, tier)
        if yard_details:
            _outside_details(build, p, w, d, door, tier)
        return build

    # Keep all three variants in the same frustum. The scenic ground is allowed
    # to extend outside the picture so the build does not read as a floating tile.
    occupied = {point for tier in range(3) for point in make(tier) if point[1] > 0}
    azimuth = degrees(atan2(side, -1))
    tilt = max(7, degrees(atan2(elevation + 1.62 - target_y, distance * hypot(side, 1))))
    pose = fit_camera(occupied, azimuth, tilt, frame_fraction=.81, aspect=1440 / 900)
    return Scene(scene_id, title, "exterior", family, p.palette(), make,
                 (pose["x"], pose["feetY"], pose["z"]), tuple(pose["target"]), 55)


EXTERIORS = (
    _exterior("oak-field-cottage", "Oak field cottage", "cottage", OAK, 12, 13, 6, _oak_cottage),
    _exterior("pine-forest-cabin", "Pine forest cabin", "porch-cabin", FOREST, 11, 9, 5, _cabin, side=-0.45),
    _exterior("medieval-market-shop", "Medieval cloth and map shop", "jettied-shop", BRICK, 13, 10, 3, _market, distance=21, target_y=6),
    _exterior("deepslate-blacksmith", "Deepslate forge and blacksmith", "forge-yard", SMITH, 15, 11, 4, _smithy, distance=20),
    _exterior("quartz-modern-villa", "Quartz and glass modern villa", "cantilever-villa", WHITE, 16, 10, 7, _modern, distance=20),
    _exterior("tile-gate-residence", "Tiled residence and entrance gate", "tiered-roof", JAPANESE, 14, 12, 7, _japanese, distance=22, side=-0.37, target_y=6),
    _exterior("oak-grain-barn", "Grain barn and hay yard", "gambrel-barn", OAK, 16, 13, 7, _barn, distance=21),
    _exterior("brick-freight-warehouse", "Brick freight warehouse", "loading-bay", BRICK, 16, 11, 7, _warehouse, distance=20),
    _exterior("timber-glass-greenhouse-v2", "Timber and glass greenhouse", "glasshouse", GREENHOUSE, 10, 14, 5,
              _greenhouse, elevation=6.8, distance=16, side=.73, target_y=3.1, yard_details=False),
    _exterior("covered-stone-bridge", "Roofed bridge over a blue-stone channel", "covered-bridge", FOREST, 16, 14, 8, _bridge, distance=19, side=0.51),
    _exterior("stone-watermill", "Stone watermill with timber wheel", "watermill", FOREST, 14, 13, 5, _mill, distance=21, side=0.65, target_y=5.5),
    _exterior("sandstone-courtyard-home", "Sandstone home and shaded courtyard", "sandstone-courtyard", LIME, 14, 11, 4, _sandstone, distance=19),
    _exterior("brick-row-houses", "Brick row houses with twin chimneys", "row-houses", BRICK, 15, 11, 2, _row_house, distance=22, side=-0.34, target_y=5.6),
    _exterior("ridge-watchtower", "Stone watchtower with timber guardroom", "watchtower", FOREST, 14, 12, 6, _watchtower, elevation=8.0, distance=24, target_y=8.0),
    _exterior("timber-roadside-inn", "Timber roadside inn with long veranda", "roadside-inn", FOREST, 16, 14, 7, _inn, distance=21, side=-0.35, target_y=5.2),
    _exterior("mangrove-raised-house", "Raised mangrove house and stair landing", "raised-house", MUD, 11, 11, 6, _raised_house, distance=21, target_y=6.2),
    _exterior("cherry-garden-teahouse", "Cherry teahouse and stone garden", "garden-teahouse", CHERRY, 15, 12, 6, _teahouse, distance=18),
    _exterior("spruce-stables", "Spruce stables with three open stalls", "stables", FOREST, 15, 9, 7, _stables, distance=18, side=-0.28),
)


def _interior_shell(b: Build, w: int, d: int, h: int, p: Materials, tier: int,
                    floor: str, windows: tuple[int, ...]) -> None:
    b.box((-3, -1, -3), (w + 3, -1, d + 3), "dirt")
    b.box((-3, 0, -3), (w + 3, 0, d + 3), p.ground)
    b.box((0, -2, 0), (w, -1, d), p.stone)
    b.box((0, 0, 0), (w, 0, d), floor)
    b.box((0, h, 0), (w, h, d), p.roof)
    for x in (0, w):
        b.box((x, 1, 0), (x, h - 1, d), p.wall)
        b.box((x, 1, 1), (x, 1, d - 1), p.stone)
    for z in (0, d):
        b.box((0, 1, z), (w, h - 1, z), p.wall)
        for x in range(1, w):
            _stone(b, x, 1, z, p, x, w)
    for x in (0, w):
        for z in (0, d):
            b.box((x, 1, z), (x, h, z), p.beam)
    for z in (d // 3, d - 1):
        beam = p.beam.replace("axis=y", "axis=x")
        b.box((0, h - 1, z), (w, h - 1, z), beam)
    for x, z in ((w // 3, 1), (2 * w // 3, d // 2), (w // 3, d - 2)):
        b.place(x, h, z, "ochre_froglight" if p is not WHITE else "pearlescent_froglight")
    for x in windows:
        b.box((x, 2, d), (x + 1, 3, d), "glass")
        if tier:
            b.box((x, 1, d - 1), (x + 1, 1, d - 1), _slab(p.joinery, "top"))
    b.box((w, 2, 3), (w, 3, 5), "glass")
    if tier:
        b.box((w - 1, 1, 3), (w - 1, 1, 5), _slab(p.joinery, "top"))
        _door(b, 2, 1, 0, p.joinery)


def _floor_inlay(b: Build, x0: int, x1: int, z0: int, z1: int, outer: str, center: str) -> None:
    b.box((x0, 0, z0), (x1, 0, z1), outer)
    b.box((x0 + 1, 0, z0 + 1), (x1 - 1, 0, z1 - 1), center)


def _interior_table(b: Build, x: int, z: int, width: int, depth: int, p: Materials,
                    tier: int, top: str, *, chairs: bool = True) -> None:
    for edge in (x, x + width - 1):
        for end in (z, z + depth - 1):
            b.place(edge, 1, end, p.beam)
            if tier:
                b.place(edge, 1, end, f"{p.joinery}_fence")
    b.box((x, 2, z), (x + width - 1, 2, z + depth - 1), top if tier == 0 else _slab(p.joinery))
    if tier and chairs:
        for seat in range(x, x + width, 2):
            b.place(seat, 1, z - 1, _stairs(p.joinery, "north"))
            b.place(seat, 1, z + depth, _stairs(p.joinery, "south"))


def _kitchen(b: Build, p: Materials, tier: int) -> None:
    b.box((2, 1, 8), (10, 1, 8), "stripped_oak_wood")
    b.box((3, 2, 8), (6, 2, 8), "smooth_stone")
    b.box((8, 2, 8), (10, 2, 8), "smooth_stone")
    b.box((10, 1, 5), (10, 1, 8), "stripped_oak_wood")
    b.box((10, 2, 5), (10, 2, 8), "smooth_stone")
    b.place(7, 1, 8, "smoker[facing=north,lit=false]")
    b.place(10, 1, 6, "furnace[facing=west,lit=false]")
    b.place(2, 1, 8, "crafting_table")
    b.place(3, 1, 8, "barrel[facing=north,open=false]")
    b.place(8, 1, 8, "barrel[facing=north,open=false]")
    b.box((6, 3, 8), (8, 3, 8), "bricks")
    b.place(7, 4, 8, "bricks")
    b.box((1, 1, 5), (1, 2, 6), "barrel[facing=east,open=false]")
    _floor_inlay(b, 3, 8, 3, 7, "polished_andesite", "smooth_stone")
    _interior_table(b, 5, 5, 3, 1, p, tier, "stripped_oak_wood")
    if tier:
        b.box((6, 3, 7), (8, 3, 7), _stairs("brick", "south", "top"))
        for x in (4, 5, 6, 9):
            b.place(x, 1, 7, _trapdoor("oak", "south", opened=True))
    if tier == 2:
        b.place(3, 3, 8, "potted_fern")
        b.place(8, 3, 8, "lantern[hanging=false,waterlogged=false]")
        b.place(10, 3, 5, "potted_dead_bush")


def _library(b: Build, p: Materials, tier: int) -> None:
    for x0, x1 in ((1, 3), (5, 7), (9, 12)):
        b.box((x0, 1, 10), (x1, 4, 10), "bookshelf")
        b.box((x0, 5, 10), (x1, 5, 10), p.wood)
        if tier:
            b.box((x0, 4, 9), (x1, 4, 9), _slab("spruce", "top"))
    b.box((12, 1, 6), (12, 4, 9), "bookshelf")
    b.box((2, 1, 6), (2, 3, 8), "bookshelf")
    for x in (4, 8):
        b.box((x, 1, 10), (x, 5, 10), p.beam)
    b.place(10, 1, 10, "chiseled_bookshelf[facing=north]")
    _floor_inlay(b, 4, 11, 4, 8, "brown_terracotta", "red_terracotta")
    _interior_table(b, 5, 6, 4, 2, p, tier, "spruce_planks")
    if tier:
        b.place(9, 1, 8, "lectern[facing=north,has_book=false,powered=false]")
        b.place(11, 1, 9, _stairs("spruce", "east"))
    if tier == 2:
        b.place(5, 6, 9, "lantern[hanging=true,waterlogged=false]")
        b.place(12, 5, 6, "potted_azalea_bush")


def _workshop(b: Build, p: Materials, tier: int) -> None:
    b.box((3, 1, 9), (10, 1, 9), "barrel[facing=north,open=false]")
    b.box((4, 2, 9), (10, 2, 9), "dark_oak_planks")
    b.box((11, 1, 5), (11, 2, 9), "deepslate_bricks")
    b.place(4, 1, 9, "crafting_table")
    b.place(5, 1, 9, "smithing_table")
    b.place(7, 1, 9, "blast_furnace[facing=north,lit=false]")
    b.place(11, 1, 6, "furnace[facing=west,lit=false]")
    b.place(11, 1, 7, "furnace[facing=west,lit=false]")
    b.place(10, 1, 9, "fletching_table")
    b.box((4, 1, 5), (7, 1, 5), "stripped_dark_oak_wood")
    # A wall-side raised cabinet reads as a workbench overhang from the low camera.
    b.box((5, 2, 5), (7, 2, 5), "polished_deepslate")
    b.box((5, 3, 5), (7, 3, 5), "dark_oak_planks")
    b.place(5, 3, 4, "smithing_table")
    b.place(6, 3, 4, "polished_deepslate")
    if tier:
        b.place(4, 1, 5, _stairs("dark_oak", "east"))
        b.place(6, 3, 4, _slab("polished_deepslate", "top"))
        b.place(8, 3, 9, "anvil[facing=north]")
        b.place(11, 3, 8, "grindstone[face=floor,facing=west]")
    if tier == 2:
        b.place(5, 4, 4, "lantern[hanging=false,waterlogged=false]")


def _living_room(b: Build, p: Materials, tier: int) -> None:
    b.box((5, 1, 9), (9, 3, 9), "bricks")
    b.box((6, 3, 9), (8, 5, 9), "bricks")
    b.box((6, 1, 9), (8, 1, 9), "polished_granite")
    b.place(7, 1, 9, "furnace[facing=north,lit=false]")
    b.box((4, 2, 9), (10, 2, 9), "polished_granite")
    b.box((1, 1, 6), (1, 3, 8), "bookshelf")
    b.box((11, 1, 4), (11, 1, 8), "dark_oak_planks")
    b.box((11, 2, 4), (11, 2, 8), "stripped_spruce_wood")
    _floor_inlay(b, 4, 9, 4, 8, "brown_terracotta", "green_terracotta")
    _interior_table(b, 6, 6, 2, 1, p, tier, "spruce_planks", chairs=False)
    if tier:
        b.box((10, 1, 4), (10, 1, 8), _stairs("spruce", "east"))
        b.place(10, 1, 3, _trapdoor("spruce", "south", opened=True))
        b.place(10, 1, 9, _trapdoor("spruce", "north", opened=True))
        b.box((5, 3, 8), (9, 3, 8), _slab("spruce", "top"))
    if tier == 2:
        b.place(5, 4, 8, "potted_fern")
        b.place(9, 4, 8, "lantern[hanging=false,waterlogged=false]")


def _dining_hall(b: Build, p: Materials, tier: int) -> None:
    _floor_inlay(b, 3, 12, 3, 10, "white_terracotta", "red_terracotta")
    b.box((2, 1, 10), (6, 1, 10), "barrel[facing=north,open=false]")
    b.box((2, 2, 10), (6, 2, 10), "stripped_dark_oak_wood")
    b.box((11, 1, 10), (13, 1, 10), "oak_planks")
    b.box((11, 2, 10), (13, 2, 10), "smooth_sandstone")
    for x in (2, 11):
        b.box((x, 3, 10), (x + 1, 4, 10), "bookshelf")
    _interior_table(b, 5, 5, 7, 2, p, tier, "stripped_dark_oak_wood")
    if tier:
        for x in (4, 8, 12):
            b.place(x, 3, 8, _trapdoor("dark_oak", "north"))
        b.place(4, 1, 5, _stairs("dark_oak", "west"))
        b.place(12, 1, 6, _stairs("dark_oak", "east"))
    if tier == 2:
        b.place(4, 3, 10, "potted_dandelion")
        b.place(12, 3, 10, "potted_poppy")
        b.place(5, 3, 10, "lantern[hanging=false,waterlogged=false]")


def _enchanting(b: Build, p: Materials, tier: int) -> None:
    _floor_inlay(b, 3, 10, 3, 9, "polished_blackstone", "purple_terracotta")
    for x, z in ((3, 6), (3, 7), (3, 8), (3, 9), (4, 9), (5, 9), (6, 9), (7, 9),
                 (8, 9), (9, 9), (9, 8), (9, 7), (9, 6)):
        b.box((x, 1, z), (x, 2, z), "bookshelf")
        if tier:
            b.place(x, 3, z, _slab("dark_oak"))
    b.place(6, 1, 7, "polished_blackstone")
    b.place(6, 2, 7, "obsidian" if tier == 0 else "enchanting_table")
    b.place(10, 1, 3, "bookshelf")
    b.place(11, 1, 3, "chiseled_bookshelf[facing=north]")
    if tier:
        b.place(10, 2, 3, "lectern[facing=north,has_book=false,powered=false]")
        b.place(7, 1, 5, _stairs("polished_blackstone", "north"))
    if tier == 2:
        b.place(6, 6, 7, "lantern[hanging=true,waterlogged=false]")
        b.place(11, 2, 3, "potted_warped_fungus")


def _pantry(b: Build, p: Materials, tier: int) -> None:
    for z in (5, 7, 9):
        b.box((2, 1, z), (4, 1, z), "barrel[facing=up,open=false]")
        b.place(2, 2, z, "barrel[facing=north,open=false]")
        b.place(4, 2, z, "melon")
    b.box((9, 1, 5), (9, 3, 9), "barrel[facing=west,open=false]")
    b.box((3, 1, 10), (7, 2, 10), "oak_planks")
    b.box((3, 3, 10), (7, 3, 10), "barrel[facing=north,open=false]")
    b.place(5, 1, 10, "bookshelf")
    b.place(9, 1, 3, "smoker[facing=west,lit=false]")
    b.place(7, 1, 5, "hay_block[axis=x]")
    if tier:
        b.box((8, 3, 5), (8, 3, 9), _slab("oak", "top"))
        b.box((3, 2, 9), (7, 2, 9), _slab("spruce", "top"))
        b.place(5, 1, 9, _stairs("spruce", "south"))
        b.place(7, 1, 6, _trapdoor("oak", "north", opened=True))
    if tier == 2:
        b.place(7, 2, 5, "lantern[hanging=false,waterlogged=false]")
        b.place(4, 4, 10, "potted_brown_mushroom")


def _map_room(b: Build, p: Materials, tier: int) -> None:
    b.box((2, 1, 9), (9, 1, 9), "stripped_spruce_wood")
    b.place(3, 1, 9, "cartography_table")
    b.place(4, 1, 9, "barrel[facing=north,open=false]")
    b.place(7, 1, 9, "cartography_table")
    b.place(8, 1, 9, "loom[facing=north]")
    b.box((2, 2, 9), (9, 2, 9), "smooth_sandstone")
    b.box((10, 1, 4), (10, 3, 7), "bookshelf")
    b.box((2, 2, 10), (8, 4, 10), "white_terracotta")
    b.box((3, 3, 10), (7, 3, 10), "stripped_oak_log[axis=x]")
    _floor_inlay(b, 4, 9, 4, 8, "brown_terracotta", "yellow_terracotta")
    _interior_table(b, 5, 6, 3, 1, p, tier, "oak_planks")
    if tier:
        b.place(8, 2, 7, "lectern[facing=west,has_book=false,powered=false]")
        b.place(8, 1, 7, "stripped_oak_wood")
        b.place(3, 4, 9, _trapdoor("oak", "south", opened=True))
    if tier == 2:
        b.place(2, 3, 9, "potted_cactus")
        b.place(9, 3, 9, "lantern[hanging=false,waterlogged=false]")


def _pottery(b: Build, p: Materials, tier: int) -> None:
    b.box((2, 1, 8), (10, 1, 8), "mud_bricks")
    b.box((2, 2, 8), (10, 2, 8), "smooth_sandstone")
    b.box((8, 1, 5), (10, 1, 5), "terracotta")
    b.box((2, 1, 4), (2, 1, 7), "barrel[facing=up,open=false]")
    b.place(5, 1, 8, "furnace[facing=north,lit=false]")
    b.place(6, 1, 8, "furnace[facing=north,lit=false]")
    b.box((5, 3, 8), (6, 4, 8), "bricks")
    b.place(7, 1, 8, "crafting_table")
    _floor_inlay(b, 3, 7, 4, 7, "orange_terracotta", "brown_terracotta")
    if tier:
        b.box((3, 2, 7), (9, 2, 7), _slab("smooth_sandstone", "top"))
        b.place(4, 1, 6, _stairs("oak", "west"))
        b.place(5, 3, 7, _trapdoor("oak", "south", opened=True))
    if tier == 2:
        for x in (8, 10):
            b.place(x, 2, 5, "decorated_pot")
        b.place(3, 3, 8, "potted_cactus")
        b.place(10, 3, 8, "potted_red_tulip")
        b.place(4, 3, 8, "lantern[hanging=false,waterlogged=false]")


def _tea_room(b: Build, p: Materials, tier: int) -> None:
    _floor_inlay(b, 3, 10, 4, 8, "stripped_spruce_wood", "birch_planks")
    for x in (3, 7, 10):
        b.box((x, 1, 9), (x, 4, 9), "stripped_cherry_log[axis=y]")
    b.box((4, 2, 9), (6, 4, 9), "white_terracotta")
    b.box((8, 2, 9), (9, 4, 9), "white_terracotta")
    b.box((2, 1, 9), (10, 1, 9), "cherry_planks")
    b.box((11, 1, 4), (11, 1, 8), "stripped_cherry_wood")
    b.place(11, 2, 8, "bookshelf")
    b.box((5, 1, 6), (8, 1, 7), "stripped_dark_oak_wood")
    if tier:
        b.box((5, 1, 6), (8, 1, 7), _slab("dark_oak"))
        b.place(4, 1, 6, _stairs("cherry", "west"))
        b.place(9, 1, 7, _stairs("cherry", "east"))
        b.place(10, 2, 9, _trapdoor("cherry", "south", opened=True))
    if tier == 2:
        b.place(11, 2, 5, "potted_cherry_sapling")
        b.place(4, 2, 9, "potted_bamboo")
        b.place(7, 5, 8, "lantern[hanging=true,waterlogged=false]")


def _sunroom(b: Build, p: Materials, tier: int) -> None:
    b.box((2, 2, 9), (10, 4, 9), "glass")
    b.box((11, 2, 3), (11, 4, 7), "glass")
    b.box((2, 1, 8), (9, 1, 8), "moss_block")
    b.box((10, 1, 4), (10, 1, 8), "moss_block")
    b.box((2, 1, 7), (9, 1, 7), "waxed_weathered_copper")
    b.box((9, 1, 4), (9, 1, 6), "waxed_weathered_copper")
    _interior_table(b, 4, 5, 3, 1, p, tier, "spruce_planks", chairs=False)
    if tier:
        b.box((2, 1, 7), (9, 1, 7), _slab("waxed_weathered_cut_copper", "top"))
        b.box((9, 1, 4), (9, 1, 6), _slab("waxed_weathered_cut_copper", "top"))
        b.place(4, 1, 6, _stairs("spruce", "west"))
    if tier == 2:
        b.place(8, 2, 8, "decorated_pot")
        for x in (2, 5):
            b.place(x, 2, 8, "azalea_leaves[persistent=true]")
        b.place(10, 2, 5, "flowering_azalea_leaves[persistent=true]")
        b.place(3, 2, 8, "poppy")
        b.place(4, 2, 8, "azalea")
        b.place(7, 2, 8, "allium")
        b.place(10, 2, 6, "azure_bluet")
        b.place(6, 2, 8, "potted_fern")


def _modern_loft(b: Build, p: Materials, tier: int) -> None:
    b.box((2, 2, 10), (8, 5, 10), "glass")
    b.box((13, 2, 3), (13, 4, 8), "glass")
    b.box((8, 3, 7), (12, 3, 9), "smooth_quartz")
    b.box((10, 1, 6), (12, 2, 9), "polished_deepslate")
    b.box((10, 4, 9), (12, 5, 9), "bookshelf")
    b.box((2, 1, 9), (7, 1, 9), "polished_deepslate")
    b.box((3, 2, 9), (7, 2, 9), "smooth_quartz")
    b.place(5, 1, 9, "furnace[facing=north,lit=false]")
    b.place(4, 1, 9, "cartography_table")
    _floor_inlay(b, 4, 8, 4, 7, "gray_concrete", "smooth_stone")
    _interior_table(b, 5, 5, 3, 1, p, tier, "smooth_quartz", chairs=False)
    if tier:
        for x in (8, 9, 10, 11):
            b.place(x, 4, 7, "birch_fence")
        b.place(11, 1, 4, _stairs("smooth_quartz", "south"))
        b.place(11, 2, 5, _stairs("smooth_quartz", "south"))
        b.place(11, 3, 6, _stairs("smooth_quartz", "south"))
        b.place(9, 2, 9, _trapdoor("birch", "east", opened=True))
    if tier == 2:
        b.place(8, 4, 8, "potted_bamboo")
        b.place(7, 3, 9, "potted_azalea_bush")


def _interior(scene_id: str, title: str, family: str, p: Materials, w: int, d: int, h: int,
              floor: str, windows: tuple[int, ...], furnish: Callable[[Build, Materials, int], None],
              *, eye: tuple[float, float, float] = (2.15, 1.12, 1.35),
              target: tuple[float, float, float] | None = None) -> Scene:
    def make(tier: int) -> State:
        build = Build()
        _interior_shell(build, w, d, h, p, tier, floor, windows)
        furnish(build, p, tier)
        return build

    aim = target if target is not None else (w * 0.57, 2.1, d - 1.8)
    return Scene(scene_id, title, "interior", family, p.palette(), make, eye, aim, 55)


INTERIORS = (
    _interior("farmhouse-kitchen", "Farmhouse kitchen and cooking counter", "farmhouse-kitchen", OAK, 11, 9, 5,
              "oak_planks", (2, 8), _kitchen, target=(6.4, 2.15, 7.6)),
    _interior("spruce-library", "Spruce library and reading table", "library", FOREST, 13, 11, 7,
              "spruce_planks", (2, 10), _library, eye=(2.45, 1.35, 1.7), target=(7.3, 2.6, 9.5)),
    _interior("blackstone-workshop", "Blackstone workshop and tool benches", "workshop", SMITH, 12, 10, 5,
              "polished_tuff", (2, 8), _workshop, eye=(2.6, 1.02, 1.25), target=(6.3, 2.35, 8.6)),
    _interior("brick-hearth-living-room", "Brick hearth and paneled living room", "hearth-room", FOREST, 12, 10, 6,
              "spruce_planks", (2, 9), _living_room, target=(7.1, 2.25, 8.8)),
    _interior("inn-dining-hall", "Inn dining hall and long trestle table", "banquet-room", BRICK, 14, 11, 7,
              "dark_oak_planks", (3, 7, 11), _dining_hall, eye=(3.1, 1.45, 1.35), target=(8.2, 2.65, 8.75)),
    _interior("deep-enchanting-room", "Deep stone enchanting room and book alcove", "enchanting-room", SMITH, 12, 11, 7,
              "deepslate_tiles", (2, 9), _enchanting, eye=(6.3, 1.1, 1.15), target=(6.4, 2.35, 8.55)),
    _interior("oak-cool-pantry", "Oak pantry with barrels and preserved food", "pantry", OAK, 10, 11, 5,
              "stone_bricks", (4,), _pantry, eye=(5.3, 1.2, 1.35), target=(5.8, 1.95, 8.4)),
    _interior("sandstone-map-room", "Sandstone map room and drafting table", "map-room", LIME, 11, 11, 6,
              "smooth_sandstone", (2, 8), _map_room, target=(6.45, 2.35, 8.75)),
    _interior("terracotta-pottery-room", "Pottery workshop and kiln wall", "pottery-room", LIME, 11, 9, 6,
              "orange_terracotta", (3, 8), _pottery, eye=(7.5, 1.18, 1.45), target=(5.8, 2.1, 7.6)),
    _interior("cherry-tea-room", "Cherry tea room with a low table", "tea-room", CHERRY, 12, 10, 6,
              "cherry_planks", (4, 8), _tea_room, target=(6.7, 1.95, 8.1)),
    _interior("copper-potting-sunroom", "Copper sunroom with potting beds", "potting-sunroom", COPPER, 11, 9, 6,
              "spruce_planks", (), _sunroom, target=(6.8, 2, 7.7)),
    _interior("quartz-modern-loft", "Quartz loft and mezzanine studio", "modern-loft", WHITE, 13, 10, 7,
              "stripped_birch_wood", (3, 6), _modern_loft, target=(7.4, 2.7, 8.2)),
)


def iter_scenes() -> Iterator[Scene]:
    """Yield the stable pilot order with distinct layout families."""
    yield from EXTERIORS
    yield from INTERIORS
