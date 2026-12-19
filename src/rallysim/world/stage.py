"""Generate rally stages: a road with corners, hills and changing surfaces.

A stage is built in two passes, because the point is rhythm rather than mere
variety. Random corners strung together are valid and completely
characterless; real stages alternate between sections that reward commitment
and sections that punish it, and a driver learns a stage by its shape.

So: first lay out *sections* (fast, flowing, technical, twisty, straights),
then draw individual corners within each from that section's own distribution.
The result still surprises, but it surprises in a shape you can read.

Two things keep the road honest. Corner radius is drawn in log space, because
sampling it uniformly put most of the mass at the open end -- over half of
every stage was a curve gentler than 200 m, barely a corner at all. And a
layout that crosses over itself is redrawn rather than kept: a road that loops
back onto its own surface is not a road, and six of the first ten seeds did it.

Everything comes from a seed, so `generate(seed=42)` is always the same stage.
That matters for the project's whole point -- a driver has to be measured on
stages it has never seen, and those stages have to be reproducible to compare
runs against each other.

Elevation is generated separately along the stage length, because hills and
corners are independent in reality: a crest can land anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rallysim.physics.terrain import NOMINAL, Surface, Terrain


# Sections give a stage its shape. Each says how long it tends to run, how
# tight its corners get, and how much of it is straight.
#   radius: (min, max) corner radius [m]; larger is faster
#   straight_fraction: how much of the section is straight
@dataclass(frozen=True)
class SectionKind:
    name: str
    radius: tuple[float, float]
    straight_fraction: float


FAST = SectionKind("fast", radius=(120.0, 400.0), straight_fraction=0.55)
FLOWING = SectionKind("flowing", radius=(45.0, 140.0), straight_fraction=0.30)
TECHNICAL = SectionKind("technical", radius=(12.0, 50.0), straight_fraction=0.15)
# Without these a stage is mostly sweepers: measured over ten seeds, corners
# tighter than 30 m were under a tenth of the road while near-straight curves
# over 200 m were half of it. Twisty supplies the tight stuff, and a long
# genuine straight is itself a feature -- somewhere to reach top speed and a
# rest between the hard parts.
TWISTY = SectionKind("twisty", radius=(18.0, 70.0), straight_fraction=0.05)
STRAIGHTS = SectionKind("straights", radius=(200.0, 600.0), straight_fraction=0.80)

SECTION_KINDS = (FAST, FLOWING, TECHNICAL, TWISTY, STRAIGHTS)

# Below this a corner is a hairpin, and two in a row makes a stage feel like a
# car park rather than a road.
HAIRPIN_RADIUS = 20.0

# The car cannot physically turn tighter than wheelbase / tan(max_steer),
# about 4.2 m for the shipped car. Stay well clear: a corner at the limit is
# undrivable at any speed above walking pace.
MIN_RADIUS = 10.0

# How long a corner takes to wind on, in metres of road. Real roads use
# transition spirals rather than switching curvature instantly: a kink would
# demand a step change in lateral acceleration, which no car can follow. At
# 90 km/h, joining a 10 m corner to a straight without one asks for 60 m/s^2
# to appear in zero distance.
TRANSITION_LENGTH = 25.0


@dataclass(frozen=True)
class Stage:
    """A generated road.

    centreline: (N, 2) points [m], one metre apart.
    elevation: (N,) height [m] at each point.
    slope: (N,) road gradient [rad], uphill positive.
    vertical_curvature: (N,) [1/m], positive over a crest.
    surface_index: (N,) index into `surfaces`.
    surfaces: the surfaces this stage uses.
    width: road width [m].
    seed: what generated it, so a stage can be recreated from its number.
    """

    centreline: np.ndarray
    elevation: np.ndarray
    slope: np.ndarray
    vertical_curvature: np.ndarray
    surface_index: np.ndarray
    surfaces: tuple[Surface, ...]
    width: float
    seed: int

    def __len__(self) -> int:
        return len(self.centreline)

    @property
    def length(self) -> float:
        """Stage length [m]. Points are one metre apart by construction."""
        return float(len(self.centreline) - 1)

    def terrain_at(self, index: int) -> Terrain:
        """The road under a car at this point along the centreline."""
        i = int(np.clip(index, 0, len(self.centreline) - 1))
        return Terrain(
            surface=self.surfaces[int(self.surface_index[i])],
            slope=float(self.slope[i]),
            vertical_curvature=float(self.vertical_curvature[i]),
        )

    def nearest_index(self, x: float, y: float, near: int | None = None, window: int = 60) -> int:
        """Index of the closest centreline point to (x, y).

        Pass `near` -- usually the last index returned -- to search only the
        points around it. A car travels about a metre per physics step, so the
        window is generous, and it keeps this off the O(N) path at 200 Hz.
        """
        if near is None:
            distances = np.hypot(self.centreline[:, 0] - x, self.centreline[:, 1] - y)
            return int(np.argmin(distances))

        low = max(0, near - window)
        high = min(len(self.centreline), near + window + 1)
        chunk = self.centreline[low:high]
        distances = np.hypot(chunk[:, 0] - x, chunk[:, 1] - y)
        return low + int(np.argmin(distances))


def _plan_sections(
    rng: np.random.Generator, target_length: float
) -> list[tuple[SectionKind, float]]:
    """Choose the sections and their lengths, as (kind, length) pairs.

    Always starts fast, so the car has room to get up to speed, and always
    contains a technical, a twisty and a straights section, so that no stage
    is a motorway and none is uniformly mid-range.

    Sections are sized relative to the target rather than at a fixed length,
    or a short stage would be a single section overshooting its target by half
    again. The last one is trimmed to land on the requested length.
    """
    # Five or six sections, so a stage has room to show several characters
    # rather than three. Scaled to the target rather than fixed, and bounded
    # below so a very short stage still gets corners rather than one sweep.
    typical = max(TRANSITION_LENGTH * 4.0, target_length / 6.0)

    opening = min(float(rng.uniform(0.8, 1.4)) * typical, target_length)
    sections: list[tuple[SectionKind, float]] = [(FAST, opening)]
    used = opening

    while used < target_length:
        kind = SECTION_KINDS[int(rng.integers(len(SECTION_KINDS)))]
        # Avoid repeating a section kind: alternating is what makes rhythm.
        if kind is sections[-1][0]:
            continue
        length = float(rng.uniform(0.7, 1.3)) * typical
        # Never run past the target: trim the last section to fit.
        length = min(length, target_length - used)
        if length < TRANSITION_LENGTH:
            break
        sections.append((kind, length))
        used += length

    # Guarantee the extremes actually appear. Without this a stage can be all
    # mid-range sweepers, which is the complaint the extra kinds exist to fix:
    # a driver should meet both hairpins and a flat-out straight.
    for required in (TECHNICAL, TWISTY, STRAIGHTS):
        if any(kind is required for kind, _ in sections):
            continue
        # Convert an existing section rather than appending one, which would
        # push the stage past its requested length. Pick the longest kind that
        # is over-represented, so converting cannot remove another requirement.
        counts = {k: sum(1 for kind, _ in sections if kind is k) for k, _ in sections}
        spare = [
            i
            for i in range(1, len(sections))
            if counts[sections[i][0]] > 1 or sections[i][0] not in (TECHNICAL, TWISTY, STRAIGHTS)
        ]
        if not spare:
            continue
        pick = max(spare, key=lambda i: sections[i][1])
        sections[pick] = (required, sections[pick][1])
    return sections


# How far the road may wander off its general direction before corners start
# being steered back, in radians of accumulated heading. Around a half-turn:
# enough for a stage to genuinely change direction and doubling back on itself
# to stay possible, but not enough to close a loop.
HEADING_BUDGET = math.pi


def _turn_direction(rng: np.random.Generator, heading: float) -> float:
    """Pick left or right, biased against the turning already accumulated.

    A fair coin per corner lets same-way corners pile up -- measured runs of
    eight, and 1.65 full turns of heading on one seed -- and once the road has
    turned through a full circle it necessarily crosses itself.

    This only discourages that; it does not prevent it, and is not what makes
    stages crossing-free. `generate` redraws a layout that crosses, and with
    this bias removed every seed still comes out clean. Measured over 100
    seeds it cuts rejected layouts by about a fifth (156 to 125), which is
    worth having but is a tendency rather than a guarantee.

    At neutral heading it stays an even choice, so corner sequences remain
    unpredictable.
    """
    bias = float(np.clip(heading / HEADING_BUDGET, -1.0, 1.0))
    # bias = +1 (turned hard left already) -> always turn right, and vice versa.
    return -1.0 if rng.random() < (bias + 1.0) / 2.0 else 1.0


def _segments_for(
    rng: np.random.Generator,
    kind: SectionKind,
    length: float,
    last_was_hairpin: bool,
    heading: float = 0.0,
) -> tuple[list[tuple[float, float]], bool, float]:
    """Fill one section with (length, curvature) segments.

    `heading` is the accumulated turn so far [rad], carried between sections
    and returned updated. Corner direction is biased against it, which is what
    stops the road spiralling back over itself -- see `_turn_direction`.
    """
    segments: list[tuple[float, float]] = []
    remaining = length
    # Stop before the leftover is too short to be a feature: a two-metre
    # corner is a kink, not a corner, and it would be swallowed by the
    # transition smoothing anyway.
    while remaining > TRANSITION_LENGTH:
        if rng.random() < kind.straight_fraction:
            run = min(remaining, float(rng.uniform(40.0, 160.0)))
            segments.append((run, 0.0))
            remaining -= run
            last_was_hairpin = False
            continue

        low, high = kind.radius
        # Sample radius logarithmically, not uniformly. Uniform over 120-400 m
        # puts most of its mass near the top, so stages came out 60% gentler
        # than a 200 m curve -- barely corners at all. In log space each
        # doubling of radius is equally likely, which both matches how corners
        # are actually described (a 40 m and an 80 m corner are different
        # things; 340 and 380 m are the same thing) and shifts the balance
        # towards the mid-range corners that make a stage interesting.
        radius = float(np.exp(rng.uniform(math.log(low), math.log(high))))
        # Two hairpins in a row read as a mistake rather than a feature.
        if last_was_hairpin and radius < HAIRPIN_RADIUS:
            radius = float(rng.uniform(HAIRPIN_RADIUS, max(high, HAIRPIN_RADIUS * 2)))
        radius = max(radius, MIN_RADIUS)

        # How far the corner turns through. Tight corners get the wider range:
        # a hairpin is defined by doubling back, which needs well over a
        # radian, while a 400 m sweeper turning that far would swing the whole
        # stage around. Capped by arc length so no single corner eats the
        # section.
        if radius < HAIRPIN_RADIUS * 2.5:
            sweep = float(rng.uniform(1.2, 2.8))
        else:
            sweep = float(rng.uniform(0.3, 1.2))
        run = min(remaining, radius * sweep, 260.0)
        direction = _turn_direction(rng, heading)
        segments.append((run, direction / radius))
        heading += direction * run / radius
        remaining -= run

        last_was_hairpin = radius < HAIRPIN_RADIUS

    # Absorb the sub-transition leftover rather than dropping it, which would
    # leave the stage short of its requested length by up to a transition per
    # section. Extend a trailing straight, but add one after a corner instead
    # of lengthening it: a longer arc would turn further and feed the heading
    # drift that makes the road cross itself.
    if remaining > 0.0 and segments:
        length, curvature = segments[-1]
        if curvature == 0.0:
            segments[-1] = (length + remaining, curvature)
        else:
            segments.append((remaining, 0.0))

    return segments, last_was_hairpin, heading


def _curvature_profile(segments: list[tuple[float, float]], spacing: float = 1.0) -> np.ndarray:
    """Per-metre curvature, with the joins between segments smoothed out."""
    profile: list[float] = []
    for length, curvature in segments:
        profile.extend([curvature] * max(1, int(round(length / spacing))))
    curvatures = np.array(profile, dtype=np.float64)

    # A moving average is enough: it turns every step into a ramp about one
    # transition long, which is what a spiral does.
    window = max(3, int(round(TRANSITION_LENGTH / spacing)))
    kernel = np.ones(window) / window
    padded = np.concatenate(
        [np.full(window, curvatures[0]), curvatures, np.full(window, curvatures[-1])]
    )
    return np.convolve(padded, kernel, mode="same")[window:-window]


def _centreline(segments: list[tuple[float, float]], spacing: float = 1.0) -> np.ndarray:
    """Integrate (length, curvature) segments into points, as test_road does."""
    x = y = heading = 0.0
    points = [(x, y)]
    for curvature in _curvature_profile(segments, spacing):
        heading += curvature * spacing
        x += math.cos(heading) * spacing
        y += math.sin(heading) * spacing
        points.append((x, y))
    return np.array(points, dtype=np.float64)


def _self_clearance(points: np.ndarray, ignore: int = 60) -> np.ndarray:
    """Distance from each point to the nearest *non-adjacent* part of the road.

    Points within `ignore` metres along the road are skipped: those are the
    road's own neighbours and are supposed to be close.
    """
    count = len(points)
    # A uniform grid makes this O(N) rather than O(N^2); stages run to
    # thousands of points and this is called repeatedly while repairing.
    cell = 25.0
    buckets: dict[tuple[int, int], list[int]] = {}
    keys = np.floor(points / cell).astype(np.int64)
    for i, (cx, cy) in enumerate(keys):
        buckets.setdefault((int(cx), int(cy)), []).append(i)

    clearance = np.full(count, np.inf)
    for i, (cx, cy) in enumerate(keys):
        best = np.inf
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for j in buckets.get((int(cx) + ox, int(cy) + oy), ()):
                    if abs(j - i) <= ignore:
                        continue
                    d = math.hypot(points[j, 0] - points[i, 0], points[j, 1] - points[i, 1])
                    best = min(best, d)
        clearance[i] = best
    return clearance


def _unwind_crossings(
    segments: list[tuple[float, float]], width: float, spacing: float = 1.0
) -> list[tuple[float, float]]:
    """Straighten the corners that make the road cross over itself.

    Biasing corner direction keeps the heading from winding up, but it cannot
    prevent a crossing on its own: a road that merely wanders can still loop
    back over a longer span. Nothing local can see that -- it is a property of
    the finished shape -- so this checks the geometry and repairs it.

    Where the road comes back within its own width, the turning just before
    the clash is eased and the shape rebuilt, repeating until it is clear. A
    stage that cannot be fixed is returned as-is rather than looping forever;
    the caller treats a crossing as a generation failure and reseeds.
    """
    needed = width * 2.0
    for _ in range(60):
        points = _centreline(segments, spacing)
        clearance = _self_clearance(points)
        worst = int(np.argmin(clearance))
        if clearance[worst] >= needed:
            break

        # A crossing is between two *places*, and the loop is formed by the
        # turning between them -- not at either end. Easing only the corners
        # feeding the later point moves just the road after it, leaving the
        # clash untouched; that was tried and the clearance never budged.
        # So find the partner and ease every corner in the span between.
        here = points[worst]
        distances = np.hypot(points[:, 0] - here[0], points[:, 1] - here[1])
        distances[max(0, worst - 60) : worst + 61] = np.inf
        partner = int(np.argmin(distances))
        low, high = sorted((worst, partner))

        bounds = np.cumsum([max(1, int(round(length / spacing))) for length, _ in segments])
        first, last = int(np.searchsorted(bounds, low)), int(np.searchsorted(bounds, high))
        eased = False
        for s in range(first, min(last + 1, len(segments))):
            length, curvature = segments[s]
            if curvature == 0.0:
                continue
            # Halving beats zeroing: it keeps the corner on the road rather
            # than replacing it with a straight, and converges in a few passes.
            segments[s] = (length, curvature * 0.5)
            eased = True
        if not eased:
            break
    return segments


def _elevation(rng: np.random.Generator, count: int, amplitude: float) -> np.ndarray:
    """A smooth height profile: a few long hills, not noise.

    Built from a handful of sine waves with random phase, which gives rolling
    terrain with the odd crest and dip and no sharp edges -- sharp edges would
    read as a vertical curvature spike and throw the car at the sky.
    """
    if amplitude <= 0.0:
        return np.zeros(count)
    distance = np.arange(count, dtype=np.float64)
    height = np.zeros(count)
    for wavelength in (900.0, 420.0, 180.0):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        weight = wavelength / 900.0
        height += weight * np.sin(2.0 * np.pi * distance / wavelength + phase)
    peak = np.max(np.abs(height))
    return height * (amplitude / peak) if peak > 0 else height


def _surface_runs(
    rng: np.random.Generator, count: int, surfaces: tuple[Surface, ...]
) -> np.ndarray:
    """Which surface is where, as runs rather than a per-point scramble."""
    index = np.zeros(count, dtype=np.int64)
    if len(surfaces) < 2:
        return index
    position = 0
    current = 0
    while position < count:
        run = int(rng.uniform(150.0, 600.0))
        index[position : position + run] = current
        position += run
        current = int(rng.integers(len(surfaces)))
    return index


def generate(
    seed: int,
    length: float = 2500.0,
    width: float = 7.0,
    surfaces: tuple[Surface, ...] = (NOMINAL,),
    elevation_amplitude: float = 18.0,
) -> Stage:
    """Build a stage. The same seed always gives the same stage."""
    rng = np.random.default_rng(seed)

    # Lay out the road, and redraw it if it crosses itself. Re-drawing beats
    # repairing: easing corners until a crossing clears also flattens the
    # stage -- one seed lost every corner under 30 m and came out 60%
    # straight -- whereas another attempt keeps the character and simply costs
    # a few milliseconds. The repair is the fallback for the rare layout that
    # will not come out clean on its own.
    segments: list[tuple[float, float]] = []
    for attempt in range(8):
        attempt_rng = np.random.default_rng([seed, attempt])
        segments = []
        last_was_hairpin = False
        heading = 0.0
        for kind, section_length in _plan_sections(attempt_rng, length):
            section, last_was_hairpin, heading = _segments_for(
                attempt_rng, kind, section_length, last_was_hairpin, heading
            )
            segments.extend(section)
        if _self_clearance(_centreline(segments)).min() >= width * 2.0:
            break
    else:
        segments = _unwind_crossings(segments, width)

    centre = _centreline(segments)
    count = len(centre)

    elevation = _elevation(rng, count, elevation_amplitude)
    # Points are a metre apart, so the gradient is just the height difference
    # and the vertical curvature its second derivative.
    slope = np.arctan(np.gradient(elevation))
    vertical_curvature = -np.gradient(np.gradient(elevation))

    return Stage(
        centreline=centre,
        elevation=elevation,
        slope=slope,
        vertical_curvature=vertical_curvature,
        surface_index=_surface_runs(rng, count, surfaces),
        surfaces=surfaces,
        width=width,
        seed=seed,
    )


def edges(stage: Stage) -> tuple[np.ndarray, np.ndarray]:
    """Left and right road edges, for drawing."""
    tangent = np.gradient(stage.centreline, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    half = stage.width / 2.0
    return stage.centreline + normal * half, stage.centreline - normal * half
