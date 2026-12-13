"""Generate rally stages: a road with corners, hills and changing surfaces.

A stage is built in two passes, because the point is rhythm rather than mere
variety. Random corners strung together are valid and completely
characterless; real stages alternate between sections that reward commitment
and sections that punish it, and a driver learns a stage by its shape.

So: first lay out *sections* (fast, flowing, technical), then draw individual
corners within each from that section's own distribution. The result still
surprises, but it surprises in a shape you can read.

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

SECTION_KINDS = (FAST, FLOWING, TECHNICAL)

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
    contains at least one technical section, so no stage is a motorway.

    Sections are sized relative to the target rather than at a fixed length,
    or a short stage would be a single section overshooting its target by half
    again. The last one is trimmed to land on the requested length.
    """
    # Three or four sections is the shape we want whatever the stage length,
    # so scale them rather than fixing them. Bounded below so a very short
    # stage still gets corners rather than one long sweep.
    typical = max(TRANSITION_LENGTH * 4.0, target_length / 4.0)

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

    if not any(kind is TECHNICAL for kind, _ in sections):
        # Convert the longest non-opening section rather than appending one,
        # which would push the stage past its requested length.
        longest = max(range(1, len(sections)), key=lambda i: sections[i][1], default=None)
        if longest is None:
            sections.append((TECHNICAL, min(typical, target_length)))
        else:
            sections[longest] = (TECHNICAL, sections[longest][1])
    return sections


def _segments_for(
    rng: np.random.Generator, kind: SectionKind, length: float, last_was_hairpin: bool
) -> tuple[list[tuple[float, float]], bool]:
    """Fill one section with (length, curvature) segments."""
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
        radius = float(rng.uniform(low, high))
        # Two hairpins in a row read as a mistake rather than a feature.
        if last_was_hairpin and radius < HAIRPIN_RADIUS:
            radius = float(rng.uniform(HAIRPIN_RADIUS, max(high, HAIRPIN_RADIUS * 2)))
        radius = max(radius, MIN_RADIUS)

        # Tighter corners are shorter, or the road doubles back on itself.
        sweep = float(rng.uniform(0.4, 1.6))  # radians of turn
        run = min(remaining, radius * sweep)
        direction = 1.0 if rng.random() < 0.5 else -1.0
        segments.append((run, direction / radius))
        remaining -= run
        last_was_hairpin = radius < HAIRPIN_RADIUS

    return segments, last_was_hairpin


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

    segments: list[tuple[float, float]] = []
    last_was_hairpin = False
    for kind, section_length in _plan_sections(rng, length):
        section, last_was_hairpin = _segments_for(rng, kind, section_length, last_was_hairpin)
        segments.extend(section)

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
