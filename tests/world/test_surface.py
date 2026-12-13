from pathlib import Path

import numpy as np
import pytest
import yaml
from rallysim.core.config import ConfigError, load_car
from rallysim.physics.terrain import NOMINAL, Surface, on_surface
from rallysim.physics.tyre import lateral_force, peak_slip_angle
from rallysim.world.surface import load_surfaces

CONFIG = Path(__file__).resolve().parents[2] / "config"
SURFACE_FILE = CONFIG / "surfaces" / "default.yaml"
CAR_FILE = CONFIG / "cars" / "lancia_delta_s4.yaml"


def surface_data():
    return yaml.safe_load(SURFACE_FILE.read_text(encoding="utf-8"))


def write(tmp_path, data):
    path = tmp_path / "surfaces.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture
def tyre():
    return load_car(CAR_FILE).tyre_front


def test_shipped_surfaces_load():
    surfaces = load_surfaces(SURFACE_FILE)
    assert "tarmac" in surfaces
    assert surfaces["tarmac"].name == "tarmac"


def test_nominal_surface_leaves_the_tyre_alone(tyre):
    """Code paths with no world must behave exactly as they always have."""
    assert on_surface(tyre, NOMINAL) is tyre


def test_grip_scale_scales_peak_force(tyre):
    half = Surface("half", grip_scale=0.5, stiffness_scale=1.0, rolling_resistance=0.0)
    load = np.array([4000.0])
    angle = np.radians(np.array([8.0]))
    assert abs(lateral_force(angle, load, on_surface(tyre, half))[0]) == pytest.approx(
        abs(lateral_force(angle, load, tyre)[0]) / 2.0
    )


def test_lower_stiffness_moves_the_grip_peak_later(tyre):
    """Why loose surfaces feel floaty rather than merely slow.

    A softer surface needs the tyre slid further before it makes its best
    force, so the car has to be driven at a larger slip angle.
    """
    loose = Surface("loose", grip_scale=1.0, stiffness_scale=0.6, rolling_resistance=0.0)
    assert peak_slip_angle(on_surface(tyre, loose)) > peak_slip_angle(tyre)


def test_shipped_surfaces_are_ordered_by_grip():
    """Sanity on the shipped values: ice must not out-grip tarmac."""
    s = load_surfaces(SURFACE_FILE)
    order = ["tarmac", "wet_tarmac", "gravel", "loose_gravel", "snow", "ice"]
    grips = [s[name].grip_scale for name in order]
    assert grips == sorted(grips, reverse=True)
    # Looser surfaces also build grip more slowly.
    stiffnesses = [s[name].stiffness_scale for name in order]
    assert stiffnesses == sorted(stiffnesses, reverse=True)


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_surfaces(tmp_path / "nope.yaml")


def test_file_without_surfaces_block_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="surfaces"):
        load_surfaces(write(tmp_path, {"something_else": {}}))


def test_missing_keys_are_listed(tmp_path):
    data = surface_data()
    del data["surfaces"]["gravel"]["grip_scale"]
    with pytest.raises(ConfigError, match="grip_scale"):
        load_surfaces(write(tmp_path, data))


def test_non_positive_scales_are_rejected(tmp_path):
    for key in ("grip_scale", "stiffness_scale"):
        data = surface_data()
        data["surfaces"]["gravel"][key] = 0.0
        with pytest.raises(ConfigError, match=key):
            load_surfaces(write(tmp_path, data))


def test_negative_rolling_resistance_is_rejected(tmp_path):
    data = surface_data()
    data["surfaces"]["gravel"]["rolling_resistance_m_s2"] = -0.1
    with pytest.raises(ConfigError, match="rolling_resistance"):
        load_surfaces(write(tmp_path, data))
