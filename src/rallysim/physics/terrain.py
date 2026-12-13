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


# Scaling nothing: the car's tyres exactly as configured.
NOMINAL = Surface(name="nominal", grip_scale=1.0, stiffness_scale=1.0, rolling_resistance=0.0)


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
