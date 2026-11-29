"""Deterministic architecture, controlled variants and capture schedule for visible-block-training-v1."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import product
import json
from pathlib import Path
import random


SPEC_PATH = Path(__file__).with_name("visible-block-recipes-v1.json")
SPEC = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
PALETTES = SPEC["palettes"]
CLOCK = {"noon": 6000, "morning": 400, "afternoon": 11400, "dusk": 12400}
SECONDARY_LIGHTS = ("morning", "afternoon", "dusk")
DIRECTIONS = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}
SMOKE_FAMILIES = tuple(SPEC["smoke"]["families"])
SHAPE_TYPES = ("lightning_rod", "fence_gate", "trapdoor", "stairs", "fence", "slab", "door")
EXPECTED_FRAMES = 27_648


class Build:
    def __init__(self, seed, family_number):
        rng = random.Random(65_587 + seed * 59 + family_number * 193)
        self.w = 13 + seed % 6 * 2 + rng.randrange(2)
        self.h = 7 + seed // 6 * 2 + rng.randrange(2)
        self.d = rng.randrange(5, 11)
        self.offset = rng.randrange(2, 5)
        self.cells = {}

    def box(self, x, X, y, Y, z, Z, role="wall"):
        for pos in product(range(x, X), range(y, Y), range(z, Z)):
            self.cells[pos] = role

    def cut(self, x, X, y, Y, z, Z):
        for pos in product(range(x, X), range(y, Y), range(z, Z)):
            self.cells.pop(pos, None)

    def room(self, x, X, y, Y, z, Z):
        """Open interior behind an exterior wall, with a rear face visible through its opening."""
        self.box(x, X, y, y + 1, z, Z, "trim")
        self.box(x, X, y, Y, z, z + 1)
        self.box(x, x + 1, y, Y, z, Z)
        self.box(X - 1, X, y, Y, z, Z)
        self.box(x, X, y, Y, Z - 1, Z)
        self.cut(x + 2, X - 2, y + 1, Y - 2, Z - 1, Z)

    def arch(self, x, X, y, Y, z, Z):
        self.cut(x, X, y, Y - 1, z, Z)
        self.cut(x + 1, X - 1, Y - 1, Y, z, Z)

    def posts(self, xs, zs, y, Y):
        for x, z in product(xs, zs):
            self.box(x, x + 1, y, Y, z, z + 1, "accent")

    def gable(self, x, X, y, z, Z, peak):
        for xx in range(x, X):
            top = y + min(xx - x, X - 1 - xx, peak)
            self.box(xx, xx + 1, top, top + 1, z, Z, "trim")


def walls(b, motif):
    w, h, d, m = b.w, b.h, b.d, b.w // 2
    b.box(0, w, 0, 1, -d, 2, "trim")
    b.box(0, w, 1, h - 1, -d, -d + 1, "accent")
    b.box(0, w, 1, h, 0, 1)
    if motif == "repeated-arcade":
        bay = 4 + b.offset % 2
        for x in range(1, w - bay, bay):
            b.arch(x, x + bay - 1, 1, h - 2, 0, 1)
    elif motif == "staggered-windows":
        for x in range(2, w - 2, 4):
            y = 1 + x // 4 % 2 * (h // 3)
            b.cut(x, x + 2, y, y + 2, 0, 1)
        b.box(0, w, h, h + 1, -1, 2, "trim")
    elif motif == "stepped-opening":
        for level in range(3):
            b.cut(2 + level, w - 2 - level, 1, h - 4 + level, 0, 1)
        b.box(m - 2, m + 3, h, h + 2, -2, 1, "trim")
    elif motif == "screen-wall":
        for x in range(2, w - 1, 2):
            b.cut(x, x + 1, 1, h - 1, 0, 1)
        b.posts((0, w - 1), (-d + 1, 1), 1, h + 1)
    elif motif == "split-doorway":
        b.arch(2, m - 1, 1, h - 2, 0, 1)
        b.cut(m + 2, w - 2, 2, h - 1, 0, 1)
        b.box(m - 1, m + 2, 1, h + 1, -1, 2, "trim")
    else:  # cloister-wall
        b.arch(m - 2, m + 3, 1, h - 1, 0, 1)
        for x in (1, w - 4):
            b.cut(x, x + 3, 2, h - 2, 0, 1)
            b.box(x, x + 3, 1, 2, -1, 2, "trim")
        b.box(0, w, h, h + 1, -d - 1, 2, "trim")


def corners(b, motif):
    w, h, d, o = b.w, b.h, b.d, b.offset
    if motif == "stepped-return":
        b.box(0, w, 0, h, -d, -d + 1)
        for z in range(-d + 1, o):
            b.box(0, 2, 0, h - (z + d) // 3, z, z + 1, "trim")
    elif motif == "deep-l-corner":
        b.box(0, w, 0, h, -d, -d + 1)
        b.box(w - 2, w, 0, h + 2, -d, o)
        b.cut(w - 2, w, 2, h - 2, -d // 2, -1)
        b.box(1, w, h + 2, h + 3, -d - 1, -d + 2, "trim")
        b.posts((1,), (-d,), h, h + 2)
    elif motif == "courtyard-u":
        b.box(0, w, 0, h, -d, -d + 1)
        b.box(0, 2, 0, h - 1, -d, 2)
        b.box(w - 3, w, 0, h + 1, -d, 4)
        b.box(1, w - 2, 0, 1, -d + 1, 2, "trim")
        b.cut(w - 3, w, 1, 4, 0, 2)
    elif motif == "zigzag-wall":
        bay = w // 3
        for i in range(3):
            x, z = i * bay, -d + i * o
            b.box(x, w if i == 2 else x + bay + 1, 0, h - i, z, z + 1)
            if i:
                b.box(x, x + 1, 0, h, z - o, z, "trim")
    elif motif == "corner-pavilion":
        b.room(0, w // 2, 0, h, -d, 0)
        b.box(w // 2 - 1, w, 0, h - 2, -d, -d + 1)
        b.box(0, w // 2 + 1, h, h + 1, -d - 1, 2, "trim")
        b.posts((0, w // 2 - 1), (1,), 0, h)
    else:  # offset-parapets
        b.box(0, w, 0, 2, -d, 2, "trim")
        b.box(0, w, 2, h, -d, -d + 1)
        b.box(1, 3, 2, h - 1, -d + 1, 2)
        b.box(w - 3, w - 1, 2, h // 2, -d + 2, 2)
        b.box(w // 3, w, 2, h // 2 + 1, 1, 2, "accent")


def depths(b, motif):
    w, h, d, o, m = b.w, b.h, b.d, b.offset, b.w // 2
    if motif == "recessed-bays":
        b.box(0, w, 0, h, 0, 1)
        for x in range(2, w - 4, 5):
            b.cut(x, x + 3, 1, h - 1, 0, 1)
            b.box(x, x + 3, 1, h - 1, -o, -o + 1, "accent")
            b.box(x, x + 3, 0, 1, -o, 0, "trim")
            b.box(x - 1, x, 1, h - 1, -o, 0)
        b.box(0, w, 0, 2, -d, -o)
    elif motif == "projecting-oriel":
        b.box(0, w, 0, h, -d, -d + 1)
        b.room(m - 3, m + 4, h // 2, h + 2, -d + 1, 2)
        b.box(m - 4, m + 5, h + 2, h + 3, -d, 3, "trim")
        b.box(m - 2, m + 2, 0, h // 2, -d, -d + o, "accent")
    elif motif == "tiered-terrace":
        for i in range(3):
            b.box(i, w - i, i * 2, i * 2 + 1, -d, 3 - i * o, "trim")
            b.box(i, w - i, i * 2 + 1, i * 2 + 2, -d, 2 - i * o)
        b.box(2, w - 2, 6, h, -d, -d + 1, "accent")
    elif motif == "offset-piers":
        b.box(0, w, 0, h, -d, -d + 1)
        for i, x in enumerate(range(0, w - 2, 4)):
            front = -d + 2 + i % 3 * 2
            b.box(x, x + 2, 0, h - i % 2, -d, front, "trim")
        b.box(0, w, h, h + 1, -d - 1, -d + 3, "accent")
    elif motif == "recessed-loggia":
        b.room(0, w, 0, h, -d, 1)
        b.posts(range(2, w - 1, 4), (0,), 1, h)
        b.box(-1, w + 1, h, h + 1, -d - 1, 2, "trim")
        b.box(1, w - 1, 2, 3, -d + 1, -d + o, "accent")
    else:  # split-level-court
        b.box(0, m + 1, 0, 1, -d, 2, "trim")
        b.box(m + 1, w, 0, 3, -d, -o)
        b.box(m, w, 3, 4, -d, 5, "trim")
        b.box(0, m, 1, h, -d, -d + 1)
        b.box(m, w, 4, h + 2, -o, -o + 1)
        b.box(m - 1, m + 1, 1, 3, 2, 3, "accent")


def porches(b, motif):
    w, h, d, o, m = b.w, b.h, b.d, b.offset, b.w // 2
    b.room(1, w - 1, 0, h, -d, 0)
    if motif == "columned-porch":
        b.box(0, w, 0, 1, -1, o + 2, "trim")
        b.posts(range(1, w - 1, 4), (o,), 1, h - 1)
        b.box(-1, w + 1, h - 1, h, -2, o + 2, "trim")
    elif motif == "stacked-balconies":
        for y, front in ((2, o + 2), (h - 2, o)):
            b.box(0, w, y, y + 1, -2, front, "trim")
            b.posts((1, w - 2), (front - 1,), y + 1, y + 3)
        b.box(2, w - 2, h, h + 1, -d - 1, 0, "accent")
    elif motif == "side-veranda":
        b.box(w - 3, w + o, 0, 1, -d, 2, "trim")
        b.posts((w + o - 2,), (-d + 1, 0), 1, h - 2)
        b.box(w - 3, w + o + 1, h - 2, h - 1, -d - 1, 2, "trim")
    elif motif == "cantilever-balcony":
        b.box(2, w - 2, h - 3, h - 2, -1, o + 2, "trim")
        b.box(m - 2, m + 3, h - 4, h - 3, -1, o, "accent")
        b.box(0, w, 0, 1, -2, 2, "trim")
    elif motif == "log-cabin-stoop":
        b.box(1, w - 1, 1, h, -d, -d + 1, "log_x")
        b.box(1, 2, 1, h, -d, 0, "log_z")
        b.box(w - 2, w - 1, 1, h, -d, 0, "log_z")
        for x in (1, w - 2):
            b.box(x, x + 1, 1, h, -1, 0, "log_y")
        b.box(m - 3, m + 4, 0, 2, -1, o, "trim")
        b.box(m - 2, m + 3, 0, 1, o, o + 1, "trim")
        b.gable(0, w, h, -d - 1, 2, 3)
    else:  # wraparound-gallery
        b.box(-o, w, 0, 1, -d, o + 1, "trim")
        b.posts((-o + 1,), (-d + 1, -d // 2, o - 1), 1, h)
        b.posts(range(1, w - 1, 4), (o - 1,), 1, h)
        b.box(-o - 1, 2, h, h + 1, -d - 1, o + 2, "trim")
        b.box(0, w, h, h + 1, -2, o + 2, "trim")


def roofs(b, motif):
    w, h, d, o, m = b.w, b.h, b.d, b.offset, b.w // 2
    b.room(1, w - 1, 0, h, -d, 0)
    if motif == "gable-eaves":
        b.gable(-o, w + 2, h, -d - 1, 3, 4 + o % 2)
    elif motif == "lean-to":
        for z in range(-d - 1, o):
            y = h + (o - 1 - z) // 2
            b.box(0, w, y, y + 1, z, z + 1, "trim")
        b.posts((1, w - 2), (o - 1, -d - 1), 0, h)
    elif motif == "sawtooth-roof":
        for x in range(-1, w + 1):
            y = h + (x + 1) % (o + 2)
            b.box(x, x + 1, y, y + 1, -d - 1, 2, "trim")
            b.box(x, x + 1, h, y, -d, -d + 1, "accent")
    elif motif == "hip-roof":
        for i in range(1 + d // 2):
            b.box(-2 + i, w + 2 - i, h + i, h + i + 1, -d - 2 + i, 3 - i, "trim")
    elif motif == "cross-gable":
        b.gable(-1, w + 1, h, -d - 1, 3, 4)
        for z in range(-d // 2, o + 1):
            y = h + min(z + d // 2, o - z, 5)
            b.box(m - 3, m + 4, y, y + 1, z, z + 1, "accent")
        b.posts((m - 3, m + 3), (o,), 0, h)
    else:  # butterfly-roof
        for x in range(-2, w + 2):
            y = h + abs(x - m) // 2
            b.box(x, x + 1, y, y + 1, -d - 1, 3, "trim")
            if x % 3 == 0:
                b.box(x, x + 1, h, y, -d, -d + 1, "accent")


def spans(b, motif):
    w, h, d, o, m = b.w, b.h, b.d, b.offset, b.w // 2
    back = -max(d // 2, 3)
    if motif == "deck-bridge":
        b.box(0, w, h - 2, h, back, 1, "trim")
        b.box(0, 2, 0, h - 2, back, 1)
        b.box(w - 2, w, 0, h - 2, back, 1)
        b.box(2, 4, h - 4, h - 2, back + 1, 0, "accent")
        b.box(w - 4, w - 2, h - 3, h - 2, back + 1, 0, "accent")
    elif motif == "pier-viaduct":
        b.box(0, w, 0, h, back, 1)
        for x in range(1, w - 4, 5):
            b.arch(x, x + 4, 0, h - 2, back, 1)
        b.box(-1, w + 1, h, h + 1, back - 1, 2, "trim")
    elif motif == "paired-colonnades":
        for z in (0, -d):
            b.posts(range(0, w, 3), (z,), 0, h)
            b.box(0, w, h, h + 1, z - 1, z + 2, "trim")
        b.box(1, w - 1, 0, 1, -d + 1, 0, "accent")
    elif motif == "covered-bridge":
        b.box(0, w, 2, 3, back, 2, "trim")
        b.posts((0, w - 1), (0, back), 0, 3)
        b.posts(range(1, w - 1, 4), (1, back), 3, h)
        b.box(-1, w + 1, h, h + 1, back - 1, 3, "accent")
    elif motif == "offset-span":
        b.box(0, m + 2, h - 3, h - 2, -d, -1, "trim")
        b.box(m - 2, w, h - 1, h, -o, 3, "trim")
        b.box(m - 2, m + 2, h - 2, h - 1, -o, 1, "accent")
        b.posts((1,), (-d + 1, -2), 0, h - 3)
        b.posts((m, w - 2), (1,), 0, h - 1)
    else:  # aqueduct
        b.box(0, w, 0, h - 1, back, 0)
        for x in range(2, w - 3, 5):
            b.arch(x, x + 3, 0, h - 2, back, 0)
        b.box(-1, w + 1, h - 1, h, back - 2, 2, "trim")
        b.box(0, w, h, h + 2, back - 1, back, "accent")
        b.box(0, w, h, h + 1, 1, 2, "accent")


def towers(b, motif):
    w, h, d, o, m = b.w, b.h, b.d, b.offset, b.w // 2
    if motif == "offset-keep":
        b.room(1, m + 2, 0, h - 2, -d, 2)
        b.room(m - 2, w - 1, 0, h + 4, -d + 1, -1)
        b.box(m - 3, w, h + 4, h + 5, -d, 0, "trim")
        b.posts(range(m - 3, w, 2), (0,), h + 4, h + 6)
    elif motif == "paired-spires":
        for x, X, high in ((0, o + 3, h + 4), (w - o - 3, w, h + 7)):
            b.room(x, X, 0, high, -d, 1)
            b.gable(x - 1, X + 1, high, -d - 1, 2, 3)
        b.box(o + 2, w - o - 2, 1, 4, -d, -d + 1, "accent")
    elif motif == "tall-core-low-wings":
        b.room(m - 3, m + 4, 0, h + 7, -d, 1)
        b.room(0, m - 3, 0, h // 2 + 2, -d + 1, 3)
        b.room(m + 4, w, 0, h // 2 + 1, -d + 2, 2)
        b.box(m - 4, m + 5, h + 7, h + 8, -d - 1, 2, "trim")
    elif motif == "staggered-pavilions":
        for x, X, z, Z, high in ((0, m, -d, -1, h + 5), (m - 1, w, -o, 4, h + 2)):
            b.room(x, X, 0, high, z, Z)
            b.box(x - 1, X + 1, high, high + 1, z - 1, Z + 1, "trim")
    elif motif == "open-belfry":
        b.room(m - 4, m + 5, 0, h, -d, 1)
        b.box(m - 5, m + 6, h, h + 1, -d - 1, 2, "trim")
        b.posts((m - 4, m + 4), (-d, 0), h + 1, h + 5)
        b.gable(m - 5, m + 6, h + 5, -d - 1, 2, 3)
        b.box(0, w, 0, 2, -d, -d + 2, "accent")
    else:  # skywalk-towers
        b.room(0, o + 3, 0, h + 6, -d - 2, -1)
        b.room(w - o - 3, w, 0, h + 2, -d + 1, 4)
        b.box(o + 2, w - o - 2, h - 1, h, -d + 1, 0, "trim")
        b.posts(range(o + 3, w - o - 3, 3), (-1,), h, h + 3)
        b.box(o + 2, w - o - 2, h + 3, h + 4, -d, 1, "trim")


def multipart(b, motif):
    w, h, d, o, m = b.w, b.h, b.d, b.offset, b.w // 2
    if motif == "garden-pavilions":
        for x, X, z, Z, high in ((0, m, -d, -1, h), (m + 2, w + 2, 1, o + 3, h - 2)):
            b.box(x, X, 0, 1, z, Z, "accent")
            b.posts((x, X - 1), (z, Z - 1), 1, high)
            b.gable(x - 1, X + 1, high, z - 1, Z + 1, 2)
    elif motif == "yard-and-gateway":
        b.room(0, w, 0, h, -d - 5, -d)
        b.box(1, w - 1, 0, 1, -d + 1, -1, "trim")
        b.posts((m - 3, m + 3), (2,), 0, h + 2)
        b.box(m - 4, m + 5, h + 2, h + 3, 1, 4, "accent")
    elif motif == "parallel-sheds":
        for z, span in ((-d - 4, w), (1, w - o)):
            b.room(0, span, 0, h - 2, z, z + 4)
            b.gable(-1, span + 1, h - 2, z - 1, z + 5, 2)
        b.box(w - 2, w + 1, 0, 2, -1, 2, "accent")
    elif motif == "staggered-monuments":
        for x, z, high in ((1, 2, h), (m - 1, -d, h + 1), (w - 2, -d // 2, h - 2)):
            b.box(x - 1, x + 2, 0, 1, z - 1, z + 2, "trim")
            b.box(x, x + 1, 1, high, z, z + 1)
            b.box(x - 1, x + 2, high, high + 1, z - 1, z + 2, "accent")
    elif motif == "market-court":
        for x, z in ((0, -d), (m - 2, 2), (w - 2, -o - 2)):
            b.box(x, x + 4, 0, 1, z, z + 3, "accent")
            b.posts((x, x + 3), (z, z + 2), 1, h - 2)
            b.box(x - 1, x + 5, h - 2, h - 1, z - 1, z + 4, "trim")
            b.box(x, x + 4, h - 1, h, z, z + 3, "trim")
    else:  # canal-complex
        b.room(0, m, 0, h, -d - 2, -1)
        b.room(m + 3, w + 2, 0, h - 2, -d - 1, 3)
        b.box(-2, w + 3, 1, 2, 5, 7, "trim")
        b.posts((-1, m, w + 1), (6,), 0, 1)
        b.box(m - 1, m + 4, h, h + 1, -d - 1, -d + 1, "accent")


BUILDERS = {
    "walls-openings": walls, "corners-returns": corners, "depth-changes": depths,
    "porches-balconies": porches, "roofs-overhangs": roofs, "bridges-colonnades": spans,
    "towers-joined-wings": towers, "multi-part": multipart,
}


def recessed_band(cells, mode):
    """Move a narrow visible horizontal band back by one block, leaving its neighbors fixed."""
    front = max(z for x, y, z in cells if y > 0)
    front_cells = [(x, y, z) for x, y, z in cells if z == front and y > 0]
    eligible = [point for point in front_cells if (point[0], point[1], point[2] - 1) not in cells]
    if not eligible:
        eligible = front_cells
    middle = (min(y for x, y, z in cells) + max(y for x, y, z in cells)) / 2
    rows = Counter(y for x, y, z in eligible)
    ridge = min(rows, key=lambda y: (-rows[y], abs(y - middle), y))
    band = sorted(point for point in eligible if point[1] == ridge)
    band = band[len(band) // 3:len(band) // 3 + min(5, len(band))]
    changed = cells.copy()
    for point in band:
        x, y, z = point
        role = changed.pop(point)
        if mode == "set-back":
            changed.setdefault((x, y, z - 1), role)
        else:
            changed[(x, y, z + 1)] = role
    return changed


def state(block, **properties):
    properties = ",".join(f"{key}={str(value).lower()}" for key, value in sorted(properties.items()))
    return f"{block}[{properties}]" if properties else block


def shape(kind, **properties):
    return kind, properties


def placed_detail(cells, archetype, family, seed, family_number):
    """Keep the primary openings and choose attached detail from the exposed structure."""
    detail = {}
    # Give larger geometries whole contiguous trim bands. Heavy variants have a wider band budget.
    heavy = seed in (18, 23)
    budget = max(2, round(len(cells) * (0.28 if heavy else 0.11)))
    walled = archetype in ("walls-openings", "corners-returns", "depth-changes", "towers-joined-wings")
    railing = archetype in ("porches-balconies", "bridges-colonnades", "multi-part")
    north, east, south, west = DIRECTIONS
    facing = (north, east, south, west)[(seed + family_number) % 4]
    floor_y = min(y for x, y, z in cells)
    floor_front = max(z for x, y, z in cells if y == floor_y)
    # Windows remain open, including the original rear wall. New door cells occupy a distinct
    # exterior jamb location next to the foreground floor edge, with a full block as support.
    floor_candidates = sorted(p for p in cells if p[1] == floor_y and p[2] == floor_front)
    jamb = floor_candidates[len(floor_candidates) // 3]
    x, y, z = jamb
    hinge = "left" if seed % 2 else "right"
    if walled and (x, y + 1, z) not in cells and (x, y + 2, z) not in cells:
        for i, half in enumerate(("lower", "upper"), 1):
            detail[x, y + i, z] = shape("door", facing="south", half=half, hinge=hinge,
                                       open=False, powered=False)

    # Use exposed trim/deck edges as rails. Choose a continuous line so its multipart model has
    # meaningful connection states, and align the gate's hinge axis with that line.
    rails = []
    if railing:
        edge_rows = {}
        for x, y, z in cells:
            if (x, y + 1, z) not in cells and (x, y, z + 1) not in cells:
                edge_rows.setdefault((z, y), []).append(x)
        runs = [(z, y, run) for (z, y), xs in edge_rows.items() for run in contiguous_runs(xs)]
        z, y, xs = max(runs, key=lambda row: (len(row[2]), row[0], row[1], -row[2][0]))
        rail_start = max(0, len(xs) // 2 - max(4, budget // 3))
        rails = [(x, y + 1, z) for x in xs[rail_start:rail_start + max(4, min(budget, len(xs)))]]
        for point in rails:
            detail[point] = shape("fence")
        if len(rails) >= 3:
            gate = rails[len(rails) // 2]
            detail[gate] = shape("fence_gate", facing="south", in_wall=False, open=False, powered=False)

    railing_only = family == "columned-porch" and seed in (13, 16, 19)
    if railing_only:
        budget = len(detail)
    # Convert exposed trim into low profiles. Favor front edges and roof trim, preserving
    # foreground structural support for the door and railing.
    protected = {(x, y - 1, z) for x, y, z in detail}
    candidates = sorted(
        (p for p in cells.keys() - protected if (p[0], p[1], p[2] + 1) not in cells),
        key=lambda p: (cells[p] not in ("trim", "accent"), -p[2], -p[1], p[0]),
    )
    steps = ("straight", "inner_left", "inner_right", "outer_left", "outer_right")
    for i, point in enumerate(candidates[:max(0, budget - len(detail))]):
        if i % 9 in (0, 1):
            detail[point] = shape("stairs", facing=facing, half="top" if seed % 2 else "bottom",
                                  shape=steps[(seed + i) % len(steps)], waterlogged=False)
        elif i % 9 == 2 and not railing:
            detail[point] = shape("trapdoor", facing=facing, half="top" if seed % 2 else "bottom",
                                  open=bool(seed % 3), powered=False, waterlogged=False)
        else:
            detail[point] = shape("slab", type="top" if (seed + point[1]) % 2 else "bottom", waterlogged=False)

    # Recipe fixtures represent the final state deliberately. Set connection properties after all
    # replacements are selected so rail segments join only actual neighbors.
    for x, y, z in rails:
        kind, props = detail[x, y, z]
        if kind != "fence":
            continue
        for direction, (dx, dz) in DIRECTIONS.items():
            neighbor = x + dx, y, z + dz
            neighbor_kind = detail.get(neighbor, (None, None))[0]
            props[direction] = (neighbor_kind == "fence"
                                or (neighbor_kind == "fence_gate" and direction in ("east", "west"))
                                or (neighbor_kind is None and neighbor in cells))
        props["waterlogged"] = False

    if family == "butterfly-roof" and seed in (20, 23):
        roofline = max(y for x, y, z in cells)
        x, y, z = max(point for point in cells if point[1] == roofline)
        detail.pop((x, y, z), None)
        detail[x, y + 1, z] = shape("lightning_rod", facing="up", powered=False, waterlogged=False)
    return detail


def contiguous_runs(values):
    run = []
    for value in sorted(values):
        if run and value != run[-1] + 1:
            yield run
            run = []
        run.append(value)
    if run:
        yield run


def changed_detail(detail):
    """Choose the most legible hinged or low-profile state change in the pair."""
    for kind in ("fence_gate", "door", "trapdoor", "stairs", "slab"):
        matches = [point for point, (name, props) in detail.items() if name == kind]
        if matches:
            break
    x, y, z = max(matches, key=lambda p: (p[2], -abs(p[0]), p[1]))
    changed = detail.copy()
    if kind == "door":
        matches = [(x, yy, z) for xx, yy, zz in matches if (xx, zz) == (x, z)]
    else:
        matches = [(x, y, z)]
    prop = "open" if kind in ("fence_gate", "door", "trapdoor") else "half" if kind == "stairs" else "type"
    for point in matches:
        value = detail[point][1][prop]
        other = not value if prop == "open" else "top" if value == "bottom" else "bottom"
        changed[point] = (kind, {**detail[point][1], prop: other})
    return changed, f"{kind}.{prop}"


@dataclass(frozen=True)
class Layout:
    archetype: str
    family: str
    split: str
    seed: int
    family_number: int

    @cached_property
    def palette_indices(self):
        index = (self.seed + 5 * self.family_number) % len(PALETTES)
        return index, (index + len(PALETTES) // 2) % len(PALETTES)

    @property
    def id(self):
        return f"{self.family}-{self.seed:02d}"

    @property
    def pair_kind(self):
        return ("cube-cube" if self.seed < 12 else
                "cube-decorated" if self.seed < 20 else "decorated-decorated")

    @cached_property
    def palette_ids(self):
        return tuple(PALETTES[i]["id"] for i in self.palette_indices)

    @cached_property
    def _recipe(self):
        build = Build(self.seed, self.family_number)
        BUILDERS[self.archetype](build, self.family)
        cells = build.cells
        if self.pair_kind == "cube-cube":
            mode = "set-back" if self.seed % 2 == 0 else "projecting"
            return (cells, {}), (recessed_band(cells, mode), {}), f"band-depth.{mode}"
        detail = placed_detail(cells, self.archetype, self.family, self.seed, self.family_number)
        if self.pair_kind == "cube-decorated":
            kinds = {kind for kind, props in detail.values()}
            property_name = "railing" if kinds <= {"fence", "fence_gate"} else "exterior-trim"
            return (cells, {}), (cells, detail), property_name
        changed, property_name = changed_detail(detail)
        return (cells, detail), (cells, changed), property_name

    @property
    def pair_property(self):
        return self._recipe[2]

    def scene(self, member, palette):
        """Return local XYZ to vanilla block state, with unqualified Minecraft identifiers."""
        cells, detail = self._recipe[member]
        materials = PALETTES[self.palette_indices[palette]]
        wood = materials["wood"]
        full = {name: materials[name] for name in ("wall", "trim", "accent")}
        axes = ("x", "y", "z")
        for axis in axes:
            full[f"log_{axis}"] = state(f"{wood}_log", axis=axis)
        selected = dict((pos, full[role]) for pos, role in cells.items())
        for pos, (kind, props) in detail.items():
            block = kind if kind == "lightning_rod" else f"{wood}_{kind}"
            selected[pos] = state(block, **props)
        return selected

    def frames(self):
        low, high = 8 + self.seed % 5, 26 + self.seed % 7
        left, right = -(27 + self.seed % 15), 28 + (7 * self.seed) % 15
        front = -6 + (3 * self.seed) % 13
        if (self.seed + self.family_number) % 2:
            low, high = high, low
        poses = (("left", left, low), ("right", right, high), ("near-frontal", front, (low + high) / 2))
        secondary = SECONDARY_LIGHTS[(self.seed + self.seed // len(PALETTES) + self.family_number) % 3]
        for member, palette, pose, lighting in product(range(2), range(2), poses, ("noon", secondary)):
            angle, azimuth, elevation = pose
            yield dict(
                id=f"{self.id}-v{member}-p{palette}-{angle}-{lighting}",
                layout=self.id, archetype=self.archetype, family=self.family, split=self.split,
                seed=self.seed, pair_kind=self.pair_kind, pair_property=self.pair_property,
                member=member, variant=f"v{member}", palette=palette, palette_id=self.palette_ids[palette],
                angle=angle, angle_deg=azimuth, elevation_deg=elevation,
                lighting=lighting, clock_ticks=CLOCK[lighting],
            )


def iter_layouts():
    family_number = 0
    for archetype, families in SPEC["families"].items():
        for family in families:
            for seed in range(SPEC["seeds_per_family"]):
                yield Layout(archetype, family["id"], family["split"], seed, family_number)
            family_number += 1
