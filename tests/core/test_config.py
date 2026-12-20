from pathlib import Path

import pytest
import yaml

from rallysim.core.config import MODELS, ConfigError, load_car, load_sim

CONFIG = Path(__file__).resolve().parents[2] / "config"
CAR_FILE = CONFIG / "cars" / "lancia_delta_s4.yaml"
SIM_FILE = CONFIG / "sim" / "default.yaml"


def write(tmp_path, data, name="car.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def car_data():
    return yaml.safe_load(CAR_FILE.read_text(encoding="utf-8"))


def sim_data():
    return yaml.safe_load(SIM_FILE.read_text(encoding="utf-8"))


def test_shipped_configs_load():
    """Every config in the repo must load and name a model that exists.

    Deliberately does not pin which model the default selects: that is a
    choice, not a contract, and it has already changed once.
    """
    assert load_car(CAR_FILE).name == "Lancia Delta S4"
    for path in sorted((CONFIG / "sim").glob("*.yaml")):
        assert load_sim(path).model in MODELS, path


def test_units_are_converted_to_si():
    car = load_car(CAR_FILE)
    raw = car_data()
    assert car.max_power == raw["max_power_kw"] * 1000.0
    assert car.max_steer == pytest.approx(0.5236, abs=1e-3)  # 30 deg in radians


def test_tyre_params_round_trip():
    car = load_car(CAR_FILE)
    raw = car_data()["tyres"]
    assert car.tyre_front.stiffness == raw["front"]["stiffness"]
    assert car.tyre_front.friction == raw["front"]["friction"]
    assert car.tyre_rear.curvature == raw["rear"]["curvature"]


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_car(tmp_path / "nope.yaml")


def test_missing_keys_are_listed(tmp_path):
    data = car_data()
    del data["mass_kg"]
    with pytest.raises(ConfigError, match="mass_kg"):
        load_car(write(tmp_path, data))


def test_negative_mass_is_rejected(tmp_path):
    data = car_data()
    data["mass_kg"] = -1
    with pytest.raises(ConfigError, match="positive"):
        load_car(write(tmp_path, data))


def test_drive_split_round_trips():
    assert load_car(CAR_FILE).drive_split_front == car_data()["drive_split_front"]


def test_rear_wheel_drive_is_allowed(tmp_path):
    """0 means rear-wheel drive, so it must not be rejected as non-positive."""
    data = car_data()
    data["drive_split_front"] = 0.0
    assert load_car(write(tmp_path, data)).drive_split_front == 0.0


def test_drive_split_outside_zero_to_one_is_rejected(tmp_path):
    for bad in (-0.1, 1.5):
        data = car_data()
        data["drive_split_front"] = bad
        with pytest.raises(ConfigError, match="drive_split_front"):
            load_car(write(tmp_path, data))


def test_axle_distances_must_match_the_wheelbase(tmp_path):
    """A car whose axle split disagrees with its wheelbase is impossible."""
    data = car_data()
    data["cg_to_front_m"] = 1.0
    data["cg_to_rear_m"] = 1.0  # sums to 2.0, wheelbase is 2.44
    with pytest.raises(ConfigError, match="wheelbase"):
        load_car(write(tmp_path, data))


def test_tyre_block_must_have_both_axles(tmp_path):
    data = car_data()
    del data["tyres"]["rear"]
    with pytest.raises(ConfigError, match="front.*rear|rear"):
        load_car(write(tmp_path, data))


def test_tyre_missing_coefficient_is_reported(tmp_path):
    data = car_data()
    del data["tyres"]["front"]["curvature"]
    with pytest.raises(ConfigError, match="curvature"):
        load_car(write(tmp_path, data))


def test_chassis_geometry_round_trips():
    car = load_car(CAR_FILE)
    raw = car_data()
    assert car.cg_height == raw["cg_height_m"]
    assert car.track_width == raw["track_width_m"]
    assert car.front_roll_fraction == raw["front_roll_fraction"]


def test_roll_fraction_is_bounded(tmp_path):
    for bad in (-0.1, 1.5):
        data = car_data()
        data["front_roll_fraction"] = bad
        with pytest.raises(ConfigError, match="front_roll_fraction"):
            load_car(write(tmp_path, data))


def test_all_lateral_transfer_on_one_axle_is_allowed(tmp_path):
    """0 and 1 are meaningful: every bit of transfer on the rear or front."""
    for value in (0.0, 1.0):
        data = car_data()
        data["front_roll_fraction"] = value
        assert load_car(write(tmp_path, data)).front_roll_fraction == value


def test_every_model_name_loads(tmp_path):
    for name in ("kinematic", "dynamic", "dynamic4"):
        data = sim_data()
        data["model"] = name
        assert load_sim(write(tmp_path, data, "sim.yaml")).model == name


def test_zero_load_sensitivity_is_allowed(tmp_path):
    """0 is meaningful: grip stays exactly proportional to load."""
    data = car_data()
    data["tyres"]["front"]["load_sensitivity"] = 0.0
    assert load_car(write(tmp_path, data)).tyre_front.load_sensitivity == 0.0


def test_load_sensitivity_is_bounded(tmp_path):
    for bad in (-0.1, 1.0, 2.0):
        data = car_data()
        data["tyres"]["front"]["load_sensitivity"] = bad
        with pytest.raises(ConfigError, match="load_sensitivity"):
            load_car(write(tmp_path, data))


def test_tyre_curvature_is_bounded(tmp_path):
    """Past 1.0 the Magic Formula folds back and stops being a tyre."""
    data = car_data()
    data["tyres"]["front"]["curvature"] = 1.5
    with pytest.raises(ConfigError, match="curvature"):
        load_car(write(tmp_path, data))


def test_unknown_model_is_rejected(tmp_path):
    data = sim_data()
    data["model"] = "magic"
    with pytest.raises(ConfigError, match="kinematic.*dynamic|model"):
        load_sim(write(tmp_path, data, "sim.yaml"))


def test_blend_band_must_be_ordered(tmp_path):
    data = sim_data()
    data["blend_speed_low_m_s"] = 9.0
    data["blend_speed_high_m_s"] = 4.0
    with pytest.raises(ConfigError, match="blend_speed_high"):
        load_sim(write(tmp_path, data, "sim.yaml"))


def test_physics_dt_must_be_positive(tmp_path):
    data = sim_data()
    data["physics_dt_s"] = 0.0
    with pytest.raises(ConfigError, match="physics_dt"):
        load_sim(write(tmp_path, data, "sim.yaml"))


def test_top_level_must_be_a_mapping(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_car(path)


def test_the_shipped_car_has_a_livery():
    """Drawing only, but a car file is where it belongs: a second car brings
    its own colours rather than inheriting the first car's."""
    livery = load_car(CAR_FILE).livery
    assert len(livery) == 3
    for colour in livery:
        assert len(colour) == 3
        assert all(isinstance(c, int) and 0 <= c <= 255 for c in colour)


def test_a_car_without_a_livery_gets_a_default(tmp_path):
    """So a car file written before liveries existed still loads."""
    data = car_data()
    del data["livery"]
    assert load_car(write(tmp_path, data)).livery == (
        (176, 48, 40),
        (120, 30, 26),
        (255, 206, 72),
    )


def test_a_malformed_livery_is_rejected(tmp_path):
    for broken in (
        {"body": [1, 2, 3], "stripe": [1, 2, 3]},  # missing accent
        {"body": [1, 2], "stripe": [1, 2, 3], "accent": [1, 2, 3]},  # short colour
        {"body": [1, 2, 300], "stripe": [1, 2, 3], "accent": [1, 2, 3]},  # out of range
    ):
        data = car_data()
        data["livery"] = broken
        with pytest.raises(ConfigError, match="livery"):
            load_car(write(tmp_path, data))
