"""Load named road surfaces from config.

The `Surface` type itself lives in `physics.terrain`, because it is an input to
the vehicle models. This module only turns config files into them.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from rallysim.core.config import ConfigError
from rallysim.physics.terrain import Surface

_SURFACE_KEYS = ("grip_scale", "stiffness_scale", "rolling_resistance_m_s2")


def load_surfaces(path: str | Path) -> dict[str, Surface]:
    """Load a file of named surfaces, keyed by name."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "surfaces" not in data:
        raise ConfigError(f"{path}: expected a top-level 'surfaces' mapping")

    surfaces: dict[str, Surface] = {}
    for name, values in data["surfaces"].items():
        if not isinstance(values, dict):
            raise ConfigError(f"{path}: surfaces.{name} must be a mapping")
        missing = [k for k in _SURFACE_KEYS if k not in values]
        if missing:
            raise ConfigError(f"{path}: surfaces.{name} missing keys {missing}")

        # Optional: a surface that says nothing about water is simply
        # unaffected by it, which keeps third-party surface files working.
        wet = values.get("wet_grip", (1.0, 1.0, 1.0))
        if len(wet) != 3:
            raise ConfigError(
                f"{path}: surfaces.{name}.wet_grip needs three values "
                f"(dry, wet, soaked), got {len(wet)}"
            )

        # Optional, like wet_grip: a surface file that says nothing about
        # colour still loads, and gets a neutral grey.
        colour = values.get("colour", (120, 120, 120))
        if len(colour) != 3:
            raise ConfigError(
                f"{path}: surfaces.{name}.colour needs three values (R, G, B), got {len(colour)}"
            )
        if any(not 0 <= int(c) <= 255 for c in colour):
            raise ConfigError(f"{path}: surfaces.{name}.colour values must be 0-255")

        surface = Surface(
            name=str(name),
            grip_scale=float(values["grip_scale"]),
            stiffness_scale=float(values["stiffness_scale"]),
            rolling_resistance=float(values["rolling_resistance_m_s2"]),
            wet_grip=tuple(float(v) for v in wet),
            colour=tuple(int(c) for c in colour),
        )
        if any(v <= 0.0 for v in surface.wet_grip):
            raise ConfigError(f"{path}: surfaces.{name}.wet_grip values must be positive")
        for key, value in (
            ("grip_scale", surface.grip_scale),
            ("stiffness_scale", surface.stiffness_scale),
        ):
            if not value > 0.0:
                raise ConfigError(f"{path}: surfaces.{name}.{key} must be positive")
        if surface.rolling_resistance < 0.0:
            raise ConfigError(
                f"{path}: surfaces.{name}.rolling_resistance_m_s2 must not be negative"
            )
        surfaces[surface.name] = surface

    if not surfaces:
        raise ConfigError(f"{path}: no surfaces defined")
    return surfaces
