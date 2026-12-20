"""What the road is doing under the car: surface, slope and vertical curvature.

These describe one patch of road as the physics sees it. They live beside the
vehicle models rather than in `world` because they are arguments to `step`: the
models are handed a `Terrain` and never look anything up themselves, which
keeps them testable without a stage and lets the world change freely. The
`world` package builds these from config and finds the right one for a
position.

A surface scales the car's tyres rather than replacing them, so one set of tyre
coefficients describes the car and the road says how much of that grip is
really available. Two scales matter and they do different jobs:

* `grip_scale` sets how much force the tyre can make at all. Ice is about a
  seventh of dry tarmac, which at 100 km/h is the difference between a 57 m
  corner and a 382 m one.
* `stiffness_scale` sets how quickly that force builds with slip. Lowering it
  moves the force peak to a *larger* slip angle: 7 deg on tarmac, 16 on ice.
  That is why loose surfaces feel floaty rather than merely slow -- the car has
  to be slid further before it grips.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from rallysim.physics.tyre import TyreParams


@dataclass(frozen=True)
class Surface:
    """What the road is made of, as multipliers on the car's own tyres.

    name: for telemetry and, later, pace notes.
    grip_scale: peak tyre force, relative to the car's nominal surface.
    stiffness_scale: how fast grip builds with slip; lower feels floatier.
    rolling_resistance: [m/s^2] absolute, not a scale. Loose surfaces drag the
        car back noticeably more than tarmac does.
    """

    name: str
    grip_scale: float
    stiffness_scale: float
    rolling_resistance: float
    # How this surface responds to water, at dry, wet and soaked. Multipliers
    # on grip_scale, interpolated by `in_the_wet` below. Surfaces differ: a
    # shower packs loose gravel and can make it grippier before it floods,
    # while tarmac just gets slippery from the first drop.
    wet_grip: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # What it looks like, RGB. Purely for drawing -- the physics never reads
    # it. Carried on the surface rather than kept in a table in the renderer
    # so that a surface file defines a surface completely, and a new surface
    # does not need a matching edit somewhere in `viz`.
    colour: tuple[int, int, int] = (120, 120, 120)


# Scaling nothing: the car's tyres exactly as configured.
NOMINAL = Surface(name="nominal", grip_scale=1.0, stiffness_scale=1.0, rolling_resistance=0.0)

# How much more a soaked surface drags than a dry one. Standing water has to
# be pushed out of the way.
WET_DRAG = 1.6

# How much darker a soaked surface looks than a dry one.
WET_DARKEN = 0.35


def _darken(colour: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """Scale a colour's brightness, clamped to a drawable range."""
    return tuple(max(0, min(255, round(c * factor))) for c in colour)


@dataclass(frozen=True)
class Terrain:
    """The road under the car right now.

    slope: [rad] uphill positive. Costs or gives longitudinal acceleration;
        a 10% climb takes about a tenth of this car's acceleration.
    vertical_curvature: [1/m] positive over a crest, negative through a dip.
        A crest throws the car light -- at 120 km/h a 100 m crest lifts more
        than the car's whole weight -- so this scales the wheel loads.
    """

    surface: Surface = NOMINAL
    slope: float = 0.0
    vertical_curvature: float = 0.0


# The default everywhere terrain is optional. Deliberately a no-op: a model
# given FLAT behaves exactly as it did before terrain existed.
FLAT = Terrain()


def on_surface(tyre: TyreParams, surface: Surface) -> TyreParams:
    """The car's tyre as it behaves on this surface."""
    if surface.grip_scale == 1.0 and surface.stiffness_scale == 1.0:
        return tyre
    return dataclasses.replace(
        tyre,
        friction=tyre.friction * surface.grip_scale,
        stiffness=tyre.stiffness * surface.stiffness_scale,
    )


def in_the_wet(surface: Surface, wetness: float) -> Surface:
    """This surface with `wetness` of water on it, 0 dry to 1 soaked.

    Returns a new Surface rather than taking wetness through to the physics.
    That is deliberate: the models cache tyre parameters per Surface, because
    finding a tyre's peak slip angle is a search, and a wetness argument would
    leave that cache keyed on the dry surface -- handing a wet stage dry tyres.
    Resolving it once, when a stage is built, keeps the cache both correct and
    bounded, and means the models need to know nothing about water.
    """
    if wetness <= 0.0:
        return surface
    water = min(wetness, 1.0)
    dry, wet, soaked = surface.wet_grip
    # Two straight segments through the three control points, so a surface can
    # gain grip before it loses it.
    if water < 0.5:
        scale = dry + (wet - dry) * (water * 2.0)
    else:
        scale = wet + (soaked - wet) * ((water - 0.5) * 2.0)
    return dataclasses.replace(
        surface,
        name=f"{surface.name} (wet)",
        grip_scale=surface.grip_scale * scale,
        rolling_resistance=surface.rolling_resistance * (1.0 + (WET_DRAG - 1.0) * water),
        # Wet ground is darker, which is the one weather cue a top-down view
        # can give honestly.
        colour=_darken(surface.colour, 1.0 - WET_DARKEN * water),
    )


def blended(first: Surface, second: Surface, fraction: float) -> Surface:
    """Part way from one surface to another, 0 all `first` to 1 all `second`.

    What a road junction actually is. The edge where tarmac meets gravel really
    is abrupt -- but the road either side of it is not clean: cars drag material
    out of the gravel and across the tarmac, so for tens of metres past the join
    the surface is genuinely a mixture of the two. Interpolating is the honest
    model of that mixture, not a softening of the edge.

    Like `in_the_wet`, this returns a new Surface so the result can be baked
    into a stage. The models cache tyre parameters per Surface object, so a
    stage must use a handful of fixed blend steps rather than a fresh surface
    at every point -- see `world.stage._surface_profile`.
    """
    if fraction <= 0.0:
        return first
    if fraction >= 1.0:
        return second
    mix = float(fraction)

    def between(a: float, b: float) -> float:
        return a + (b - a) * mix

    return Surface(
        # The percentage matters in telemetry: without it every step of a
        # blend reads identically and there is no way to tell how far through
        # a join the car is.
        name=f"{first.name} -> {second.name} {round(mix * 100)}%",
        grip_scale=between(first.grip_scale, second.grip_scale),
        stiffness_scale=between(first.stiffness_scale, second.stiffness_scale),
        rolling_resistance=between(first.rolling_resistance, second.rolling_resistance),
        # Carried through so a blended surface still responds to water sanely
        # if it is ever wetted; in practice wetness is applied before blending.
        wet_grip=tuple(between(a, b) for a, b in zip(first.wet_grip, second.wet_grip)),
        # So a join is drawn as a gradient rather than a hard line.
        colour=tuple(
            max(0, min(255, round(between(a, b)))) for a, b in zip(first.colour, second.colour)
        ),
    )
