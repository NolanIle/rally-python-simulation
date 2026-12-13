"""Terrain effects, checked against every model that claims to support them."""

from pathlib import Path

import numpy as np
import pytest
from rallysim.core.config import load_car
from rallysim.core.state import (
    BRAKE_IN,
    SPEED,
    STEER_IN,
    THROTTLE_IN,
    YAW,
    body_slip,
    make_inputs,
    make_state,
)
from rallysim.physics.dynamic import DynamicBicycle
from rallysim.physics.dynamic4 import FourWheelDynamic
from rallysim.physics.kinematic import KinematicBicycle
from rallysim.physics.terrain import FLAT, Surface, Terrain

CAR_FILE = Path(__file__).resolve().parents[2] / "config" / "cars" / "lancia_delta_s4.yaml"
DT = 1.0 / 200.0
GRAVITY = 9.81

SLIPPERY = Surface("slippery", grip_scale=0.4, stiffness_scale=0.6, rolling_resistance=0.0)
DRAGGY = Surface("draggy", grip_scale=1.0, stiffness_scale=1.0, rolling_resistance=2.0)

MODELS = [KinematicBicycle, DynamicBicycle, FourWheelDynamic]


@pytest.fixture(params=MODELS, ids=lambda c: c.__name__)
def model(request):
    return request.param(load_car(CAR_FILE))


def at_speed(model, kmh):
    state = make_state(1, model.state_size)
    state[0, SPEED] = kmh / 3.6
    return state


def drive(model, terrain, steer=0.0, throttle=0.0, brake=0.0, seconds=2.0, state=None):
    if state is None:
        state = make_state(1, model.state_size)
    inputs = make_inputs(1)
    inputs[:, STEER_IN] = steer
    inputs[:, THROTTLE_IN] = throttle
    inputs[:, BRAKE_IN] = brake
    for _ in range(int(round(seconds / DT))):
        state = model.step(state, inputs, DT, terrain)
    return state


def yaw_rate_of(model, state, terrain, steer):
    """Yaw rate [rad/s], however the model stores it."""
    inputs = make_inputs(1)
    inputs[:, STEER_IN] = steer
    inputs[:, THROTTLE_IN] = 0.3
    after = model.step(state, inputs, DT, terrain)
    delta = after[0, YAW] - state[0, YAW]
    return abs(np.arctan2(np.sin(delta), np.cos(delta))) / DT


def cornering_grip(model, terrain, kmh=80.0, steer=0.35, seconds=6.0):
    """Sustained lateral acceleration, holding the target speed."""
    target = kmh / 3.6
    state = at_speed(model, kmh)
    inputs = make_inputs(1)
    inputs[:, STEER_IN] = steer
    for _ in range(int(round(seconds / DT))):
        error = target - state[0, SPEED]
        inputs[:, THROTTLE_IN] = np.clip(error * 0.5, 0.0, 1.0)
        inputs[:, BRAKE_IN] = np.clip(-error * 0.5, 0.0, 1.0)
        state = model.step(state, inputs, DT, terrain)
    return yaw_rate_of(model, state, terrain, steer) * abs(state[0, SPEED])


def test_omitting_terrain_matches_flat(model):
    """The argument must be genuinely optional: every existing caller relies
    on it, and the handling probe's output has to stay comparable."""
    a = at_speed(model, 100.0)
    b = a.copy()
    inputs = make_inputs(1)
    inputs[:, STEER_IN] = 0.6
    inputs[:, THROTTLE_IN] = 0.4
    for _ in range(600):
        a = model.step(a, inputs, DT)
        b = model.step(b, inputs, DT, FLAT)
    np.testing.assert_array_equal(a, b)


def test_a_slippery_surface_lowers_cornering_grip(model):
    assert cornering_grip(model, Terrain(surface=SLIPPERY)) < cornering_grip(model, FLAT)


def test_a_draggy_surface_slows_the_car(model):
    rolling = drive(model, Terrain(surface=DRAGGY), seconds=4.0, state=at_speed(model, 100.0))
    smooth = drive(model, FLAT, seconds=4.0, state=at_speed(model, 100.0))
    assert rolling[0, SPEED] < smooth[0, SPEED]


def test_a_climb_slows_the_car_and_a_descent_speeds_it_up(model):
    climb = drive(model, Terrain(slope=np.radians(6.0)), throttle=0.3, seconds=5.0)
    flat = drive(model, FLAT, throttle=0.3, seconds=5.0)
    descent = drive(model, Terrain(slope=np.radians(-6.0)), throttle=0.3, seconds=5.0)
    assert climb[0, SPEED] < flat[0, SPEED] < descent[0, SPEED]


def test_slope_costs_the_expected_acceleration(model):
    """Gravity along the road is g*sin(theta), not an invented constant."""
    grade = np.radians(10.0)
    flat = drive(model, FLAT, throttle=1.0, seconds=1.0)
    climb = drive(model, Terrain(slope=grade), throttle=1.0, seconds=1.0)
    lost = (flat[0, SPEED] - climb[0, SPEED]) / 1.0
    assert lost == pytest.approx(GRAVITY * np.sin(grade), rel=0.05)


def test_a_crest_takes_grip_away(model):
    """Going light over a brow must cost cornering grip."""
    crest = Terrain(vertical_curvature=1.0 / 150.0)
    assert cornering_grip(model, crest, kmh=100.0) < cornering_grip(model, FLAT, kmh=100.0)


def test_terrain_never_produces_nonsense(model):
    """Extreme terrain must stay finite, including a crest steep enough to
    take every bit of weight off the wheels."""
    for terrain in (
        Terrain(surface=SLIPPERY, slope=np.radians(30.0), vertical_curvature=1.0 / 20.0),
        Terrain(slope=np.radians(-30.0), vertical_curvature=-1.0 / 20.0),
    ):
        state = at_speed(model, 140.0)
        for k in range(1200):
            inputs = make_inputs(1)
            inputs[:, STEER_IN] = np.sin(k / 30.0)
            inputs[:, THROTTLE_IN] = 1.0 if k % 200 < 100 else 0.0
            inputs[:, BRAKE_IN] = 1.0 if k % 300 < 60 else 0.0
            state = model.step(state, inputs, DT, terrain)
            assert np.isfinite(state).all()


def four_wheel():
    return FourWheelDynamic(load_car(CAR_FILE))


def test_a_crest_lifts_weight_off_the_wheels():
    """The four-wheel model reports the loads, so check them directly."""
    model = four_wheel()
    state = at_speed(model, 120.0)
    weight = model.params.mass * GRAVITY
    flat = model.wheel_loads(state, 0.0, 0.0)[0].sum()
    crest = model.wheel_loads(state, 0.0, 1.0 / 200.0)[0].sum()
    dip = model.wheel_loads(state, 0.0, -1.0 / 200.0)[0].sum()
    assert flat == pytest.approx(weight)
    assert crest < flat < dip


def test_wheel_loads_stay_conserved_over_terrain():
    """The property that caught two bugs already: the four loads must add up
    to whatever the car currently weighs against the road, never more."""
    model = four_wheel()
    weight = model.params.mass * GRAVITY
    state = at_speed(model, 120.0)
    inputs = make_inputs(1)
    inputs[:, STEER_IN] = 0.8
    inputs[:, THROTTLE_IN] = 0.3
    for _ in range(400):
        state = model.step(state, inputs, DT, Terrain(vertical_curvature=1.0 / 300.0))

    for curvature in (0.0, 1.0 / 400.0, 1.0 / 150.0, 1.0 / 50.0, -1.0 / 200.0):
        for accel in (0.0, 8.0, -8.0):
            loads = model.wheel_loads(state, accel, curvature)[0]
            lift = max(1.0 - curvature * state[0, SPEED] ** 2 / GRAVITY, 0.0)
            assert loads.sum() == pytest.approx(weight * lift, rel=1e-9)
            assert (loads >= 0.0).all()


def test_a_big_enough_crest_unloads_every_wheel():
    model = four_wheel()
    state = at_speed(model, 140.0)
    loads = model.wheel_loads(state, 0.0, 1.0 / 40.0)[0]
    assert loads.sum() == pytest.approx(0.0)
    assert np.isfinite(loads).all()


def test_the_steering_cap_follows_the_surface():
    """The cap is derived from the tyre, so it must use the tyre the car is
    actually on. A softer surface peaks at a larger slip angle, so more lock
    becomes usable -- which is how a loose surface is driven."""
    model = four_wheel()
    angles = {}
    for name, surface in (("tarmac", FLAT.surface), ("slippery", SLIPPERY)):
        state = at_speed(model, 100.0)
        inputs = make_inputs(1)
        inputs[:, STEER_IN] = 1.0
        inputs[:, THROTTLE_IN] = 0.3
        for _ in range(60):
            state = model.step(state, inputs, DT, Terrain(surface=surface))
        angles[name] = abs(state[0, 4])  # STEER
    assert angles["slippery"] > angles["tarmac"]


def test_surface_tyres_are_cached():
    """Finding the peak slip angle is a 2000-point search; it must not run
    every step."""
    model = four_wheel()
    state = at_speed(model, 100.0)
    inputs = make_inputs(1)
    for _ in range(50):
        state = model.step(state, inputs, DT, Terrain(surface=SLIPPERY))
    assert len(model._tyre_cache) == 1


def test_slide_on_a_slippery_surface_still_recovers():
    """Low grip must not make the car unrecoverable, or a learned driver can
    never be trained on it.

    Recovery takes longer than on tarmac -- less grip means less force to
    straighten the car with -- so this allows twelve seconds rather than the
    two or three a grippy surface needs.
    """
    model = four_wheel()
    terrain = Terrain(surface=SLIPPERY)
    sliding = drive(
        model, terrain, steer=0.8, throttle=0.4, seconds=2.0, state=at_speed(model, 80.0)
    )
    assert abs(body_slip(sliding[0])) > np.radians(5.0)  # it really is sliding
    settled = drive(model, terrain, steer=0.0, throttle=0.2, seconds=12.0, state=sliding)
    assert abs(body_slip(settled[0])) < np.radians(5.0)
