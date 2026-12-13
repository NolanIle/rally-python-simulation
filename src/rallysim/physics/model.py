"""Interface every vehicle model implements."""

from __future__ import annotations
from typing import Protocol
import numpy as np

from rallysim.physics.terrain import FLAT, Terrain


class VehicleModel(Protocol):
    """A vehicle model advances the state of many cars at once.

    state:   (n_cars, state_size) array, common fields first (see core.state)
    inputs:  (n_cars, INPUT_SIZE) array of driver inputs
    terrain: the road under the car. Models never look this up themselves --
             the caller does, so the physics stays independent of the world.
             Defaults to flat ground with the car's own tyres.
    Returns a new state array; the input arrays are not modified.
    """

    state_size: int

    def step(
        self,
        state: np.ndarray,
        inputs: np.ndarray,
        dt: float,
        terrain: Terrain = FLAT,
    ) -> np.ndarray: ...
