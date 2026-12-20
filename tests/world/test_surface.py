import itertools
from pathlib import Path

import numpy as np
import pytest
import yaml

from rallysim.core.config import ConfigError, load_car
from rallysim.physics.terrain import NOMINAL, Surface, blended, in_the_wet, on_surface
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
    order = ["tarmac", "gravel", "loose_gravel", "snow", "ice"]
    grips = [s[name].grip_scale for name in order]
    assert grips == sorted(grips, reverse=True)
    # Looser surfaces also build grip more slowly.
    stiffnesses = [s[name].stiffness_scale for name in order]
    assert stiffnesses == sorted(stiffnesses, reverse=True)


def test_a_dry_surface_is_returned_unchanged():
    """Zero wetness must be exactly a no-op, so every dry code path and every
    existing test keeps the behaviour it had before water existed."""
    s = load_surfaces(SURFACE_FILE)["gravel"]
    assert in_the_wet(s, 0.0) is s
    assert in_the_wet(s, -1.0) is s


def test_tarmac_only_loses_grip_as_it_gets_wetter():
    s = load_surfaces(SURFACE_FILE)["tarmac"]
    grips = [in_the_wet(s, w).grip_scale for w in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert grips == sorted(grips, reverse=True)
    assert grips[-1] < grips[0]


def test_gravel_packs_before_it_floods():
    """The reason wetness is per-surface rather than one global multiplier.

    A shower packs a loose surface and briefly adds grip; a downpour washes it
    out. No single number applied to every surface can say both.
    """
    s = load_surfaces(SURFACE_FILE)["gravel"]
    dry = in_the_wet(s, 0.0).grip_scale
    damp = in_the_wet(s, 0.4).grip_scale
    soaked = in_the_wet(s, 1.0).grip_scale
    assert damp > dry
    assert soaked < dry


def test_water_adds_drag():
    s = load_surfaces(SURFACE_FILE)["gravel"]
    assert in_the_wet(s, 1.0).rolling_resistance > s.rolling_resistance


def test_wetness_is_continuous_and_clamped():
    s = load_surfaces(SURFACE_FILE)["tarmac"]
    grips = [in_the_wet(s, w / 100.0).grip_scale for w in range(101)]
    assert max(abs(b - a) for a, b in itertools.pairwise(grips)) < 0.02
    # Past soaked it cannot get any worse.
    assert in_the_wet(s, 2.0).grip_scale == pytest.approx(in_the_wet(s, 1.0).grip_scale)


def test_a_wet_surface_is_hashable_and_distinct():
    """The models cache tyre parameters keyed on the Surface object.

    If a wet surface hashed the same as its dry form, that cache would hand a
    wet stage dry tyres -- silently, with the physics looking fine.
    """
    dry = load_surfaces(SURFACE_FILE)["gravel"]
    wet = in_the_wet(dry, 0.6)
    soaked = in_the_wet(dry, 1.0)
    assert len({dry, wet, soaked}) == 3
    assert "wet" in wet.name


def test_shipped_surfaces_have_distinct_colours():
    """Colour is the only cue a top-down view gives that the road changed, so
    two surfaces that look alike are two surfaces you cannot tell apart."""
    s = load_surfaces(SURFACE_FILE)
    colours = [s[n].colour for n in ("tarmac", "gravel", "loose_gravel", "snow", "ice")]
    assert len(set(colours)) == len(colours)
    for a, b in itertools.combinations(colours, 2):
        assert sum(abs(x - y) for x, y in zip(a, b)) > 30, f"{a} and {b} look the same"


def test_wet_ground_looks_darker():
    s = load_surfaces(SURFACE_FILE)["gravel"]
    dry = sum(s.colour)
    assert sum(in_the_wet(s, 0.5).colour) < dry
    assert sum(in_the_wet(s, 1.0).colour) < sum(in_the_wet(s, 0.5).colour)


def test_a_blend_looks_like_both_surfaces():
    """So a join is drawn as a gradient rather than a hard edge.

    Checked as strictly between the two, not merely within range: returning
    one end unchanged satisfies "within range" and draws a hard edge, which
    is the bug this is here to catch.
    """
    s = load_surfaces(SURFACE_FILE)
    first, second = s["tarmac"], s["gravel"]
    half = blended(first, second, 0.5).colour
    for channel, (a, b) in enumerate(zip(first.colour, second.colour)):
        if a == b:
            continue
        assert min(a, b) < half[channel] < max(a, b), (
            f"channel {channel}: {half[channel]} is not between {a} and {b}"
        )
    # And the steps march in one direction rather than jumping at the end.
    shades = [blended(first, second, f / 4).colour[0] for f in range(5)]
    assert shades == sorted(shades) or shades == sorted(shades, reverse=True)
    assert len(set(shades)) == len(shades)


def test_colour_stays_drawable():
    """Whatever the maths does, the result has to be a usable RGB triple."""
    s = load_surfaces(SURFACE_FILE)["snow"]
    for wetness in (0.0, 0.5, 1.0):
        colour = in_the_wet(s, wetness).colour
        assert len(colour) == 3
        assert all(isinstance(c, int) and 0 <= c <= 255 for c in colour)


def test_a_surface_without_a_colour_still_loads(tmp_path):
    data = surface_data()
    del data["surfaces"]["gravel"]["colour"]
    assert load_surfaces(write(tmp_path, data))["gravel"].colour == (120, 120, 120)


def test_a_malformed_colour_is_rejected(tmp_path):
    data = surface_data()
    data["surfaces"]["gravel"]["colour"] = [10, 20]
    with pytest.raises(ConfigError, match="colour"):
        load_surfaces(write(tmp_path, data))

    data = surface_data()
    data["surfaces"]["gravel"]["colour"] = [10, 20, 300]
    with pytest.raises(ConfigError, match="colour"):
        load_surfaces(write(tmp_path, data))


def test_surfaces_without_a_wet_curve_ignore_water(tmp_path):
    """wet_grip is optional, so a surface file that predates it still works."""
    data = surface_data()
    del data["surfaces"]["gravel"]["wet_grip"]
    s = load_surfaces(write(tmp_path, data))["gravel"]
    assert in_the_wet(s, 1.0).grip_scale == pytest.approx(s.grip_scale)


def test_a_malformed_wet_curve_is_rejected(tmp_path):
    data = surface_data()
    data["surfaces"]["gravel"]["wet_grip"] = [1.0, 0.8]
    with pytest.raises(ConfigError, match="wet_grip"):
        load_surfaces(write(tmp_path, data))

    data = surface_data()
    data["surfaces"]["gravel"]["wet_grip"] = [1.0, 0.0, 0.5]
    with pytest.raises(ConfigError, match="wet_grip"):
        load_surfaces(write(tmp_path, data))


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
