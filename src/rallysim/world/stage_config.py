"""Load a stage description from config: what road to drive on.

Separate from the sim config, which says *how* to simulate -- which vehicle
model, what timestep. The two vary independently: the same gravel stage under
either physics model, the same model across tarmac and snow. Keeping them
apart stops one being duplicated every time the other changes.

This lives in `world` rather than `core.config` because it resolves surface
names into `Surface` objects, and `core` cannot import `world` without
reversing the package layering (`world -> physics -> core`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from rallysim.core.config import ConfigError
from rallysim.physics.terrain import Surface, in_the_wet
from rallysim.world.surface import load_surfaces

_STAGE_KEYS = ("seed", "length_m", "width_m", "surfaces", "wetness")


@dataclass(frozen=True)
class StageSettings:
    """Everything needed to generate a stage.

    seed: which stage. The same seed always gives the same road, which is how
        runs are compared and how a driver is tested on one it has not seen.
    surfaces: already resolved, and already wet if the stage is wet. Water is
        baked in here rather than carried into the physics -- see
        `physics.terrain.in_the_wet` for why.
    wetness: kept for telemetry and for regenerating the stage; the surfaces
        above already account for it.
    """

    seed: int
    length: float
    width: float
    surfaces: tuple[Surface, ...]
    elevation_amplitude: float
    wetness: float


def load_stage(path: str | Path, surface_file: str | Path | None = None) -> StageSettings:
    """Read a stage file, resolving its surface names and wetness."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")

    missing = [k for k in _STAGE_KEYS if k not in data]
    if missing:
        raise ConfigError(f"{path}: missing keys {missing}")

    # A stage may name its own surface set; otherwise the caller's default.
    named = data.get("surface_file")
    if named is not None:
        chosen = Path(named)
        if not chosen.is_absolute():
            chosen = path.parent / chosen
    elif surface_file is not None:
        chosen = Path(surface_file)
    else:
        raise ConfigError(f"{path}: no surface_file given, and none supplied by the caller")
    available = load_surfaces(chosen)

    names = data["surfaces"]
    if not isinstance(names, list) or not names:
        raise ConfigError(f"{path}: surfaces must be a non-empty list of names")
    unknown = [n for n in names if n not in available]
    if unknown:
        raise ConfigError(
            f"{path}: unknown surfaces {unknown}; {chosen} defines {sorted(available)}"
        )

    wetness = float(data["wetness"])
    if not 0.0 <= wetness <= 1.0:
        raise ConfigError(f"{path}: wetness must be between 0 and 1, got {wetness}")

    settings = StageSettings(
        seed=int(data["seed"]),
        length=float(data["length_m"]),
        width=float(data["width_m"]),
        surfaces=tuple(in_the_wet(available[n], wetness) for n in names),
        elevation_amplitude=float(data.get("elevation_amplitude_m", 18.0)),
        wetness=wetness,
    )

    for key, value in (
        ("length_m", settings.length),
        ("width_m", settings.width),
    ):
        if not value > 0.0:
            raise ConfigError(f"{path}: {key} must be positive")
    if settings.elevation_amplitude < 0.0:
        raise ConfigError(f"{path}: elevation_amplitude_m must not be negative")

    return settings
