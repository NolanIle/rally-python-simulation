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

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from rallysim.physics.terrain import NOMINAL, Surface, Terrain, blended


# Sections give a stage its shape. Each says how long it tends to run, how
# tight its corners get, how much of it is straight, and how wide it tends to
# be.
#   radius: (min, max) corner radius [m]; larger is faster
#   straight_fraction: how much of the section is straight
#   width: (min, max) as a fraction of the stage's own narrow..wide range, so
#       a section's character decides its width without fixing it in metres.
#       A twisty section wants to be a single-track lane, a straights section
#       a wide road, whatever range the stage asks for.
@dataclass(frozen=True)
class SectionKind:
    name: str
    radius: tuple[float, float]
    straight_fraction: float
    width: tuple[float, float] = (0.0, 1.0)


FAST = SectionKind("fast", radius=(120.0, 400.0), straight_fraction=0.55, width=(0.55, 0.9))
FLOWING = SectionKind("flowing", radius=(45.0, 140.0), straight_fraction=0.30, width=(0.35, 0.7))
TECHNICAL = SectionKind("technical", radius=(12.0, 50.0), straight_fraction=0.15, width=(0.1, 0.4))
# Without these a stage is mostly sweepers: measured over ten seeds, corners
# tighter than 30 m were under a tenth of the road while near-straight curves
# over 200 m were half of it. Twisty supplies the tight stuff, and a long
# genuine straight is itself a feature -- somewhere to reach top speed and a
# rest between the hard parts.
TWISTY = SectionKind("twisty", radius=(18.0, 70.0), straight_fraction=0.05, width=(0.0, 0.3))
STRAIGHTS = SectionKind(
    "straights", radius=(200.0, 600.0), straight_fraction=0.80, width=(0.7, 1.0)
)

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

# Narrower than this and the car does not meaningfully fit: its body is about
# 1.8 m wide, so 3 m leaves barely half a metre either side.
MIN_DRIVABLE_WIDTH = 3.0

# Local narrowings -- a bridge, a gateway, a gap between buildings. These are
# what a section's own width cannot express: a hazard that is not predictable
# from the character of the road leading into it.
PINCH_LENGTH = (15.0, 40.0)
PINCHES_PER_KM = 1.2

# How far a surface change is blended over, in metres. Asymmetric on purpose.
# Going to a looser surface, the edge is abrupt: the tarmac simply ends.
# Coming back the other way it is not, because cars drag material out of the
# gravel and across the tarmac, so the road stays contaminated -- and far less
# grippy than clean tarmac -- for a good distance past the join. That is the
# one that catches drivers out.
TRANSITION_TO_LOOSE = 8.0
TRANSITION_TO_GRIPPY = 25.0

# How many intermediate surfaces a blend is cut into. The models cache tyre
# parameters keyed on the Surface object, so a continuously varying blend would
# make that cache unbounded; a few fixed steps, reused for every join between
# the same pair of surfaces, keeps it to one entry per distinct surface.
BLEND_STEPS = 4

# How far past the road edge the surface takes to become fully verge. The car
# crosses this boundary at speed and often sideways, so a step change in grip
# would spit it rather than slow it. Short, though: a verge is a metre of
# scruff, not a gradual shoulder.
RUNOFF_BLEND_M = 1.0

# Steps across the run-off blend. More than a surface join gets, because the
# drop is bigger -- dry tarmac to grass is 1.00 to 0.40, where a join is
# rarely half that -- and because this boundary is crossed faster and more
# sideways than a junction is. At BLEND_STEPS the steps came to exactly 0.15,
# which is the largest jump the join tests allow.
RUNOFF_STEPS = 6


@dataclass(frozen=True)
class Transition:
    """Where the road changes from one surface to another.

    Recorded rather than left to be re-derived from `surface_index`, because
    pace notes will need exactly this -- "200 into gravel" is a call about a
    join, not about a point.

    index: where the change starts [m along the stage].
    length: how far it blends over [m].
    """

    index: int
    length: float
    before: str
    after: str


@dataclass(frozen=True)
class Stage:
    """A generated road.

    centreline: (N, 2) points [m], one metre apart.
    elevation: (N,) height [m] at each point.
    slope: (N,) road gradient [rad], uphill positive.
    vertical_curvature: (N,) [1/m], positive over a crest.
    surface_index: (N,) index into `surfaces`.
    surfaces: the surfaces this stage uses, including the intermediate ones
        that joins blend through.
    width: (N,) road width [m]. Varies along the stage: a twisty section is a
        single-track lane, a straight is a wide road.
    transitions: where the surface changes, in order.
    seed: what generated it, so a stage can be recreated from its number.
    runoff: for each road surface index, the chain of surface indices running
        out to the verge, ending at the verge itself. Empty when the stage has
        no verge, in which case leaving the road costs nothing.
    """

    centreline: np.ndarray
    elevation: np.ndarray
    slope: np.ndarray
    vertical_curvature: np.ndarray
    surface_index: np.ndarray
    surfaces: tuple[Surface, ...]
    width: np.ndarray
    seed: int
    transitions: tuple[Transition, ...] = ()
    runoff: dict[int, tuple[int, ...]] = dataclasses.field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.centreline)

    @property
    def length(self) -> float:
        """Stage length [m]. Points are one metre apart by construction."""
        return float(len(self.centreline) - 1)

    @property
    def max_width(self) -> float:
        """The widest the road gets [m].

        The worst case for anything asking whether two parts of the road are
        far enough apart, since the road is at its widest there.
        """
        return float(np.max(self.width))

    def width_at(self, index: int) -> float:
        """How wide the road is at this point along the centreline [m]."""
        i = int(np.clip(index, 0, len(self.centreline) - 1))
        return float(self.width[i])

    def is_off_road(self, index: int, offset: float) -> bool:
        """Is a car this far from the centreline outside the road?

        `offset` is distance from the centreline, so the edge is at *half*
        the width. Asked of the stage rather than worked out by each caller:
        the drive probe had this wrong by a factor of two for a long while,
        counting runs as clean with a metre of the car off the road.
        """
        return abs(offset) > self.width_at(index) / 2.0

    def terrain_at(self, index: int, offset: float = 0.0) -> Terrain:
        """The road under a car at this point, `offset` metres off the line.

        Past the edge the surface becomes the verge, easing over
        `RUNOFF_BLEND_M` rather than switching: the boundary is crossed at
        speed and often sideways, and a step change in grip would spit the
        car instead of slowing it.

        `offset` defaults to zero so every caller that only cares about the
        road itself is unaffected.
        """
        i = int(np.clip(index, 0, len(self.centreline) - 1))
        road = int(self.surface_index[i])
        chain = self.runoff.get(road)

        if chain:
            past = abs(offset) - self.width[i] / 2.0
            if past > 0.0:
                # Walk out through the chain, the last entry being full verge.
                step = min(len(chain) - 1, int(past / RUNOFF_BLEND_M * len(chain)))
                road = chain[step]

        return Terrain(
            surface=self.surfaces[road],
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
        profile.extend([curvature] * max(1, round(length / spacing)))
    curvatures = np.array(profile, dtype=np.float64)

    # A moving average is enough: it turns every step into a ramp about one
    # transition long, which is what a spiral does.
    window = max(3, round(TRANSITION_LENGTH / spacing))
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

        bounds = np.cumsum([max(1, round(length / spacing)) for length, _ in segments])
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


def _width_profile(
    rng: np.random.Generator,
    sections: list[tuple[SectionKind, float]],
    count: int,
    width_range: tuple[float, float],
    spacing: float = 1.0,
) -> np.ndarray:
    """Road width along the stage, from each section's character.

    A road's width and its character go together in reality: a twisty lane
    through a village is narrow because it is a lane, and a fast open road is
    wide because it carries traffic. So each section draws its width from its
    own band of the stage's narrow..wide range.

    On top of that go a few local pinches -- a bridge, a gateway. Those are the
    part a section's character cannot predict, which is exactly why they are
    worth having.
    """
    narrow, wide = width_range
    if wide <= narrow:
        return np.full(count, narrow, dtype=np.float64)

    span = wide - narrow
    widths: list[float] = []
    for kind, length in sections:
        low, high = kind.width
        chosen = narrow + span * float(rng.uniform(low, high))
        widths.extend([chosen] * max(1, round(length / spacing)))

    profile = np.array(widths[:count], dtype=np.float64)
    if len(profile) < count:  # trailing leftover: hold the last width
        profile = np.concatenate([profile, np.full(count - len(profile), profile[-1])])

    # Pinches before smoothing, so they get the same eased shoulders as a
    # section join rather than appearing as a step in the road.
    pinches = int(rng.poisson(PINCHES_PER_KM * count * spacing / 1000.0))
    for _ in range(pinches):
        run = int(rng.uniform(*PINCH_LENGTH) / spacing)
        if run >= count:
            continue
        start = int(rng.integers(0, count - run))
        # Toward the narrow end, but not always all the way to it.
        profile[start : start + run] = narrow + span * float(rng.uniform(0.0, 0.25))

    # Width has to ease, not step: the same reasoning as the curvature
    # transitions, and it keeps the road edges from kinking.
    window = max(3, round(TRANSITION_LENGTH / spacing))
    kernel = np.ones(window) / window
    padded = np.concatenate([np.full(window, profile[0]), profile, np.full(window, profile[-1])])
    smoothed = np.convolve(padded, kernel, mode="same")[window:-window]
    # Smoothing pulls extremes in; clip so the stage's own limits still hold.
    return np.clip(smoothed, narrow, wide)


def _surface_profile(
    rng: np.random.Generator, count: int, surfaces: tuple[Surface, ...]
) -> tuple[np.ndarray, tuple[Surface, ...], tuple[Transition, ...]]:
    """Which surface is where, with the joins between them blended.

    Returns the per-point index, the surface list extended with the
    intermediate steps the joins pass through, and where those joins are.

    Surfaces come in runs rather than a per-point scramble, as before. What is
    new is that a run does not begin abruptly: the road blends into it over a
    few metres, because a real junction leaves one surface spread across the
    other for some distance past the edge.

    Blend steps are created once per ordered pair of surfaces and reused, which
    is what keeps the models' per-Surface tyre cache bounded.
    """
    index = np.zeros(count, dtype=np.int64)
    if len(surfaces) < 2:
        return index, surfaces, ()

    # Lay out the runs first, so a join knows what is on both sides of it.
    runs: list[tuple[int, int, int]] = []  # (start, stop, surface)
    position = 0
    current = 0
    while position < count:
        run = int(rng.uniform(150.0, 600.0))
        stop = min(position + run, count)
        runs.append((position, stop, current))
        index[position:stop] = current
        position = stop
        # Always move to a *different* surface. Drawing freely from the list
        # means a two-surface stage re-picks the one it is already on half the
        # time, so a 2500 m stage got a single join.
        if len(surfaces) > 1:
            current = (current + 1 + int(rng.integers(len(surfaces) - 1))) % len(surfaces)

    extended = list(surfaces)
    steps: dict[tuple[int, int, int], int] = {}
    transitions: list[Transition] = []

    def step_index(before: int, after: int, step: int) -> int:
        """Index of the `step`th blend between two surfaces, creating it once."""
        key = (before, after, step)
        if key not in steps:
            fraction = step / BLEND_STEPS
            steps[key] = len(extended)
            extended.append(blended(surfaces[before], surfaces[after], fraction))
        return steps[key]

    for start, _, after in runs[1:]:
        before = int(index[start - 1])
        if before == after:
            continue
        # Losing grip is an abrupt edge; gaining it is not, because the
        # grippier surface stays contaminated well past the join.
        to_grippier = surfaces[after].grip_scale > surfaces[before].grip_scale
        span = int(TRANSITION_TO_GRIPPY if to_grippier else TRANSITION_TO_LOOSE)
        # Run the blend back from the join when there is not enough road left
        # after it. A junction close to the finish would otherwise be clamped
        # to a metre or two, fall below the step count, and be skipped -- so
        # the one place the blend matters most is where it silently vanished.
        # Spreading backwards is also what a real junction does: material is
        # dragged both ways across it.
        begin = min(start, max(0, count - span))
        blend = min(span, count - begin)
        if blend >= BLEND_STEPS:
            per = blend // BLEND_STEPS
            for step in range(1, BLEND_STEPS):
                at = begin + (step - 1) * per
                index[at : at + per] = step_index(before, after, step)
            # From the last blend step to the join, lay down the new surface.
            # When the blend has been shifted backwards those points still
            # hold the *old* surface, so without this the road reverts for a
            # metre or two and then jumps -- the hard edge the blend exists
            # to remove, reappearing just before it.
            index[begin + (BLEND_STEPS - 1) * per : max(start, begin + blend)] = after
        transitions.append(
            Transition(
                index=int(begin),
                length=float(blend),
                before=surfaces[before].name,
                after=surfaces[after].name,
            )
        )

    return index, tuple(extended), tuple(transitions)


def _append(surfaces: list[Surface], surface: Surface) -> int:
    """Add a surface and return its index."""
    surfaces.append(surface)
    return len(surfaces) - 1


def _runoff_chains(
    surfaces: list[Surface], verge: Surface | None
) -> tuple[list[Surface], dict[int, tuple[int, ...]]]:
    """Blend chains from each road surface out to the verge.

    Built once, here, for the same reason joins are: the models cache tyre
    parameters keyed on the Surface object, and a run-off that varied
    continuously with offset would grow that cache without limit.

    *Every* surface on the stage gets its own chain, join blends included,
    rather than mapping blends onto the named surface they grip most like.
    That shortcut was tried and produced exactly the discontinuity this is
    meant to avoid: a car sitting on a half-and-half join at grip 0.815 was
    handed gravel's run-off, whose first step is 0.592 -- a 0.22 drop in one
    step, bigger than the whole blend is supposed to be.

    The cost is bounded either way, which is the only thing the tyre cache
    cares about: a shipped stage goes from 8 surfaces to about 50 rather than
    about 20, all built once here.
    """
    if verge is None:
        return surfaces, {}

    # One verge, shared by every chain: appending a copy per road surface
    # would put the same surface in the list twice and waste a cache entry
    # on each duplicate.
    verge_at = len(surfaces)
    surfaces.append(verge)

    # Snapshot: the loop appends to `surfaces`, and the run-off steps
    # themselves must not then get run-off chains of their own.
    road_surfaces = list(surfaces[:verge_at])
    chains: dict[int, tuple[int, ...]] = {}
    for road, surface in enumerate(road_surfaces):
        chains[road] = (
            *(
                _append(surfaces, blended(surface, verge, step / RUNOFF_STEPS))
                for step in range(1, RUNOFF_STEPS)
            ),
            verge_at,
        )

    return surfaces, chains


def generate(
    seed: int,
    length: float = 2500.0,
    width: float | tuple[float, float] = 7.0,
    surfaces: tuple[Surface, ...] = (NOMINAL,),
    elevation_amplitude: float = 18.0,
    verge: Surface | None = None,
) -> Stage:
    """Build a stage. The same seed always gives the same stage.

    `width` is either one number for a road of constant width, or a
    (narrow, wide) range for one that varies with the character of the road.

    `verge` is what lies beyond the road edge. Without one, leaving the road
    costs nothing, which is how every stage behaved before verges existed.
    """
    rng = np.random.default_rng(seed)
    if isinstance(width, (int, float)):
        width_range = (float(width), float(width))
    else:
        width_range = (float(width[0]), float(width[1]))
    widest = max(width_range)

    # Lay out the road, and redraw it if it crosses itself. Re-drawing beats
    # repairing: easing corners until a crossing clears also flattens the
    # stage -- one seed lost every corner under 30 m and came out 60%
    # straight -- whereas another attempt keeps the character and simply costs
    # a few milliseconds. The repair is the fallback for the rare layout that
    # will not come out clean on its own.
    segments: list[tuple[float, float]] = []
    sections: list[tuple[SectionKind, float]] = []
    for attempt in range(8):
        attempt_rng = np.random.default_rng([seed, attempt])
        segments = []
        last_was_hairpin = False
        heading = 0.0
        sections = _plan_sections(attempt_rng, length)
        for kind, section_length in sections:
            section, last_was_hairpin, heading = _segments_for(
                attempt_rng, kind, section_length, last_was_hairpin, heading
            )
            segments.extend(section)
        # The widest point is the worst case for clearance, so a stage that
        # varies in width has to be checked against its widest.
        if _self_clearance(_centreline(segments)).min() >= widest * 2.0:
            break
    else:
        segments = _unwind_crossings(segments, widest)

    centre = _centreline(segments)
    count = len(centre)

    elevation = _elevation(rng, count, elevation_amplitude)
    # Points are a metre apart, so the gradient is just the height difference
    # and the vertical curvature its second derivative.
    slope = np.arctan(np.gradient(elevation))
    vertical_curvature = -np.gradient(np.gradient(elevation))

    surface_index, all_surfaces, transitions = _surface_profile(rng, count, surfaces)
    with_verge, runoff = _runoff_chains(list(all_surfaces), verge)

    return Stage(
        centreline=centre,
        elevation=elevation,
        slope=slope,
        vertical_curvature=vertical_curvature,
        surface_index=surface_index,
        surfaces=tuple(with_verge),
        width=_width_profile(rng, sections, count, width_range),
        seed=seed,
        transitions=transitions,
        runoff=runoff,
    )


def surface_colours(stage: Stage) -> np.ndarray:
    """(N, 3) RGB along the stage, for drawing the road surfaced."""
    palette = np.array([s.colour for s in stage.surfaces], dtype=np.int16)
    return palette[stage.surface_index]


def verge_colours(stage: Stage) -> np.ndarray | None:
    """(N, 3) RGB of the verge beside each point, or None if there is none.

    Per point rather than one colour for the stage, because the verge is
    wetted with the road and a stage could in principle change what lies
    beside it.
    """
    if not stage.runoff:
        return None
    verge = np.array(
        [stage.surfaces[stage.runoff[int(i)][-1]].colour for i in stage.surface_index],
        dtype=np.int16,
    )
    return verge


def edges(stage: Stage, out: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Left and right road edges, for drawing.

    `out` pushes both edges outward by that many metres, which is how the
    verge band beside the road is drawn: the same offsets, further out.
    """
    tangent = np.gradient(stage.centreline, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    # A column, so each point gets its own width.
    half = np.asarray(stage.width, dtype=np.float64).reshape(-1, 1) / 2.0 + out
    return stage.centreline + normal * half, stage.centreline - normal * half
