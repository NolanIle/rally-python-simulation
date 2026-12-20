from pathlib import Path

import numpy as np
import pytest
import yaml

from rallysim.core.config import ConfigError, load_car
from rallysim.world.stage import generate
from rallysim.world.stage_config import load_stage
from rallysim.world.surface import load_surfaces

CONFIG = Path(__file__).resolve().parents[2] / "config"
STAGES = CONFIG / "stages"
SURFACE_FILE = CONFIG / "surfaces" / "default.yaml"
CAR_FILE = CONFIG / "cars" / "lancia_delta_s4.yaml"

SHIPPED = sorted(p.name for p in STAGES.glob("*.yaml"))


def stage_data(name="default.yaml"):
    return yaml.safe_load((STAGES / name).read_text(encoding="utf-8"))


def write(tmp_path, data, name="stage.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_there_are_stages_to_load():
    assert SHIPPED, "no stage files shipped"


@pytest.mark.parametrize("name", SHIPPED)
def test_every_shipped_stage_loads(name):
    settings = load_stage(STAGES / name, SURFACE_FILE)
    assert settings.length > 0
    narrow, wide = settings.width
    assert 0 < narrow <= wide
    assert settings.surfaces
    assert 0.0 <= settings.wetness <= 1.0


def test_the_default_stage_matches_what_the_sandbox_used_to_hardcode():
    """Guards the one behaviour change nobody wants: a different default road.

    Before stage files existed the sandbox hardcoded seed 1, 7 m wide, tarmac
    and gravel. config/stages/default.yaml has to keep saying that, or
    everyone's reference stage silently changes.

    The width is now a range rather than a flat 7 m, which *is* a deliberate
    change to the default road: the point of varying width is that the
    reference stage shows it off. The old 7 m sits inside the range.
    """
    settings = load_stage(STAGES / "default.yaml", SURFACE_FILE)
    assert settings.seed == 1
    narrow, wide = settings.width
    assert narrow < 7.0 < wide
    assert settings.wetness == 0.0
    assert [s.name for s in settings.surfaces] == ["tarmac", "gravel"]


def test_wetness_is_baked_into_the_surfaces():
    """The physics never sees wetness, so the stage must apply it."""
    dry = load_surfaces(SURFACE_FILE)["gravel"]
    wet_stage = load_stage(STAGES / "gravel_wet.yaml", SURFACE_FILE)
    gravel = next(s for s in wet_stage.surfaces if s.name.startswith("gravel"))
    assert gravel.grip_scale != dry.grip_scale
    assert "wet" in gravel.name


def test_a_dry_stage_keeps_its_surfaces_untouched():
    """Equal, not identical: the stage loads its own copy of the surface file."""
    dry = load_surfaces(SURFACE_FILE)
    settings = load_stage(STAGES / "default.yaml", SURFACE_FILE)
    assert settings.surfaces[0] == dry["tarmac"]


def test_unknown_surfaces_are_reported_with_the_available_ones(tmp_path):
    data = stage_data()
    data["surfaces"] = ["tarmac", "moon_dust"]
    with pytest.raises(ConfigError, match="moon_dust") as caught:
        load_stage(write(tmp_path, data), SURFACE_FILE)
    assert "tarmac" in str(caught.value), "the error should say what is available"


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_stage(tmp_path / "nope.yaml", SURFACE_FILE)


def test_missing_keys_are_listed(tmp_path):
    for key in ("seed", "length_m", "width_m", "surfaces", "wetness"):
        data = stage_data()
        del data[key]
        with pytest.raises(ConfigError, match=key):
            load_stage(write(tmp_path, data), SURFACE_FILE)


def test_an_empty_surface_list_is_rejected(tmp_path):
    data = stage_data()
    data["surfaces"] = []
    with pytest.raises(ConfigError, match="surfaces"):
        load_stage(write(tmp_path, data), SURFACE_FILE)


def test_wetness_outside_zero_to_one_is_rejected(tmp_path):
    for bad in (-0.1, 1.5):
        data = stage_data()
        data["wetness"] = bad
        with pytest.raises(ConfigError, match="wetness"):
            load_stage(write(tmp_path, data), SURFACE_FILE)


def test_non_positive_dimensions_are_rejected(tmp_path):
    for key in ("length_m", "width_m"):
        data = stage_data()
        data[key] = 0.0
        with pytest.raises(ConfigError, match=key):
            load_stage(write(tmp_path, data), SURFACE_FILE)


def test_negative_elevation_is_rejected(tmp_path):
    data = stage_data()
    data["elevation_amplitude_m"] = -5.0
    with pytest.raises(ConfigError, match="elevation"):
        load_stage(write(tmp_path, data), SURFACE_FILE)


def test_a_flat_stage_can_be_asked_for(tmp_path):
    data = stage_data()
    data["elevation_amplitude_m"] = 0.0
    assert load_stage(write(tmp_path, data), SURFACE_FILE).elevation_amplitude == 0.0


def test_a_stage_can_name_its_own_surface_file(tmp_path):
    """So a stage can ship with surfaces the default set does not define."""
    surfaces = yaml.safe_load(SURFACE_FILE.read_text(encoding="utf-8"))
    surfaces["surfaces"]["moon_dust"] = {
        "grip_scale": 0.3,
        "stiffness_scale": 0.5,
        "rolling_resistance_m_s2": 0.5,
    }
    own = tmp_path / "surfaces.yaml"
    own.write_text(yaml.safe_dump(surfaces), encoding="utf-8")

    data = stage_data()
    data["surfaces"] = ["moon_dust"]
    data["surface_file"] = str(own)
    settings = load_stage(write(tmp_path, data), SURFACE_FILE)
    assert [s.name for s in settings.surfaces] == ["moon_dust"]


def test_a_stage_with_no_surface_file_anywhere_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="surface_file"):
        load_stage(write(tmp_path, stage_data()), surface_file=None)


@pytest.mark.parametrize("name", SHIPPED)
def test_every_shipped_stage_generates_a_drivable_road(name):
    """A stage file has to produce a road the car can actually get round.

    Checked as geometry: the grip-limited speed at every point, bounded by
    what the car can accelerate and brake between them. A wet or snowy stage
    is slower, which is the point, but it must not be impossible.
    """
    car = load_car(CAR_FILE)
    settings = load_stage(STAGES / name, SURFACE_FILE)
    stage = generate(
        settings.seed,
        length=settings.length,
        width=settings.width,
        surfaces=settings.surfaces,
        elevation_amplitude=settings.elevation_amplitude,
    )

    centre = stage.centreline
    dx, dy = np.gradient(centre[:, 0]), np.gradient(centre[:, 1])
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    bend = np.abs(dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)
    grip = np.array(
        [
            max(car.tyre_front.friction, car.tyre_rear.friction) * 9.81 * s.grip_scale
            for s in (stage.surfaces[i] for i in stage.surface_index)
        ]
    )

    speed = np.minimum(np.sqrt(grip / np.maximum(bend, 1e-9)), 60.0)
    for i in range(1, len(speed)):
        speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2 * car.max_accel))
    for i in range(len(speed) - 2, -1, -1):
        speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2 * car.max_brake))

    assert np.isfinite(speed).all()
    assert speed.min() * 3.6 > 5.0, f"{name} has a corner needing a crawl"


def test_a_stage_can_name_a_verge():
    settings = load_stage(STAGES / "default.yaml", SURFACE_FILE)
    assert settings.verge is not None
    assert settings.verge.grip_scale < min(s.grip_scale for s in settings.surfaces)


def test_the_verge_gets_wet_with_the_road():
    """Rain falls on the verge too, so it has to be wetted alongside."""
    wet = load_stage(STAGES / "gravel_wet.yaml", SURFACE_FILE)
    assert wet.verge is not None
    assert "wet" in wet.verge.name


def test_a_stage_without_a_verge_is_valid(tmp_path):
    """Leaving the road cost nothing before verges existed, and a stage file
    that says nothing about one must keep behaving that way."""
    data = stage_data()
    data.pop("verge", None)
    assert load_stage(write(tmp_path, data), SURFACE_FILE).verge is None


def test_an_unknown_verge_is_rejected(tmp_path):
    data = stage_data()
    data["verge"] = "marshmallow"
    with pytest.raises(ConfigError, match="verge"):
        load_stage(write(tmp_path, data), SURFACE_FILE)
