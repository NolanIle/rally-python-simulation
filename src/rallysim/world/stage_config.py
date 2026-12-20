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
from rallysim.world.stage import MIN_DRIVABLE_WIDTH
from rallysim.world.surface import load_surfaces

_STAGE_KEYS = ("seed", "length_m", "width_m", "surfaces", "wetness")


@dataclass(frozen=True)
class StageSettings:
    """Everything needed to generate a stage.

    seed: which stage. The same seed always gives the same road, which is how
        runs are compared and how a driver is tested on one it has not seen.
    width: (narrow, wide) in metres. Both the same for a road of constant
        width, which is what a single `width_m` in the file means.
    surfaces: already resolved, and already wet if the stage is wet. Water is
        baked in here rather than carried into the physics -- see
        `physics.terrain.in_the_wet` for why.
    wetness: kept for telemetry and for regenerating the stage; the surfaces
        above already account for it.
    verge: what is beyond the edge of the road, already wetted like the rest.
        None means leaving the road costs nothing, which is how every stage
        behaved before verges existed.
    """

    seed: int
    length: float
    width: tuple[float, float]
    surfaces: tuple[Surface, ...]
    elevation_amplitude: float
    wetness: float
    verge: Surface | None = None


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

    # What lies beyond the edge of the road. Optional: a stage that names no
    # verge behaves as every stage did before verges existed, with leaving the
    # road costing nothing.
    verge_name = data.get("verge")
    if verge_name is not None and verge_name not in available:
        raise ConfigError(
            f"{path}: unknown verge {verge_name!r}; {chosen} defines {sorted(available)}"
        )

    # A road of one width, or one that varies between two. A plain number is
    # still valid, so stage files written before width varied keep working.
    raw_width = data["width_m"]
    if isinstance(raw_width, (int, float)):
        width = (float(raw_width), float(raw_width))
    elif isinstance(raw_width, list) and len(raw_width) == 2:
        width = (float(raw_width[0]), float(raw_width[1]))
    else:
        raise ConfigError(
            f"{path}: width_m must be a number or a [narrow, wide] pair, got {raw_width!r}"
        )
    if width[0] > width[1]:
        raise ConfigError(f"{path}: width_m narrow {width[0]} is wider than wide {width[1]}")
    if width[0] < MIN_DRIVABLE_WIDTH:
        raise ConfigError(
            f"{path}: width_m {width[0]} is below {MIN_DRIVABLE_WIDTH} m, "
            f"which the car does not fit through"
        )

    settings = StageSettings(
        seed=int(data["seed"]),
        length=float(data["length_m"]),
        width=width,
        surfaces=tuple(in_the_wet(available[n], wetness) for n in names),
        elevation_amplitude=float(data.get("elevation_amplitude_m", 18.0)),
        wetness=wetness,
        # Wetted alongside the road surfaces: rain falls on the verge too.
        verge=in_the_wet(available[verge_name], wetness) if verge_name else None,
    )

    if not settings.length > 0.0:
        raise ConfigError(f"{path}: length_m must be positive")
    if settings.elevation_amplitude < 0.0:
        raise ConfigError(f"{path}: elevation_amplitude_m must not be negative")

    return settings
