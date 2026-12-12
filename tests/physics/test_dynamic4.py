import dataclasses
from pathlib import Path

import numpy as np
import pytest
from rallysim.core.config import load_car
from rallysim.core.state import (
    BRAKE_IN,
    HANDBRAKE_IN,
    SPEED,
    STEER_IN,
    THROTTLE_IN,
    VY,
    X,
    Y,
    YAW,
    YAW_RATE,
    body_slip,
    make_inputs,
    make_state,
)
from rallysim.physics.dynamic import DynamicBicycle
from rallysim.physics.dynamic4 import FourWheelDynamic

CAR_FILE = Path(__file__).resolve().parents[2] / "config" / "cars" / "lancia_delta_s4.yaml"
DT = 1.0 / 200.0

FRONT_LEFT, FRONT_RIGHT, REAR_LEFT, REAR_RIGHT = 0, 1, 2, 3


@pytest.fixture
def model() -> FourWheelDynamic:
    return FourWheelDynamic(load_car(CAR_FILE))


def at_speed(model, kmh, n_cars=1):
    state = make_state(n_cars, model.state_size)
    state[:, SPEED] = kmh / 3.6
    return state


def run(
    model, steer=0.0, throttle=0.0, brake=0.0, handbrake=0.0, seconds=2.0, state=None, n_cars=1
):
    """Hold one set of inputs; returns the final state and the peaks seen."""
    if state is None:
        state = make_state(n_cars, model.state_size)
    inputs = make_inputs(n_cars)
    inputs[:, STEER_IN] = steer
    inputs[:, THROTTLE_IN] = throttle
    inputs[:, BRAKE_IN] = brake
    inputs[:, HANDBRAKE_IN] = handbrake
    peak_slip = 0.0
    peak_yaw = 0.0
    for _ in range(int(round(seconds / DT))):
        state = model.step(state, inputs, DT)
        peak_slip = max(peak_slip, abs(body_slip(state[0])))
        peak_yaw = max(peak_yaw, abs(state[0, YAW_RATE]))
    return state, peak_slip, peak_yaw


def cornering(model, kmh, steer, seconds=7.0, throttle_bias=0.0):
    """Corner at a held speed, so the measurement is not about accelerating."""
    target = kmh / 3.6
    state = at_speed(model, kmh)
    inputs = make_inputs(1)
    inputs[:, STEER_IN] = steer
    for _ in range(int(round(seconds / DT))):
        error = target - state[0, SPEED]
        inputs[:, THROTTLE_IN] = np.clip(error * 0.5 + throttle_bias, 0.0, 1.0)
        inputs[:, BRAKE_IN] = np.clip(-error * 0.5, 0.0, 1.0)
        state = model.step(state, inputs, DT)
    return state


def with_roll(fraction):
    return FourWheelDynamic(dataclasses.replace(load_car(CAR_FILE), front_roll_fraction=fraction))


def without_load_sensitivity(cls):
    car = load_car(CAR_FILE)
    return cls(
        dataclasses.replace(
            car,
            tyre_front=dataclasses.replace(car.tyre_front, load_sensitivity=0.0),
            tyre_rear=dataclasses.replace(car.tyre_rear, load_sensitivity=0.0),
        )
    )


def test_cornering_unloads_the_inside_wheels(model):
    """The point of the model: weight moves onto the outside tyres."""
    state = cornering(model, 100.0, 0.5)
    loads = model.wheel_loads(state)[0]
    assert loads[FRONT_LEFT] < loads[FRONT_RIGHT]
    assert loads[REAR_LEFT] < loads[REAR_RIGHT]


def test_wheel_loads_always_sum_to_the_car_weight(model):
    """A lifted wheel hands its load to the other side, it does not vanish.

    Clamping each wheel at zero on its own would leave the outside wheel with
    an inflated share and invent weight the car does not have. Checked through
    the same helper `step` uses, and across braking and acceleration so the
    fore-aft transfer is covered too.
    """
    weight = model.params.mass * 9.81
    for steer in (0.0, 0.3, 0.7, 1.0):
        state = cornering(model, 100.0, steer)
        for accel_long in (0.0, 8.0, -8.0, 40.0, -40.0):
            loads = model.wheel_loads(state, accel_long)[0]
            assert loads.sum() == pytest.approx(weight, rel=1e-9)
            assert (loads >= 0.0).all()


def test_wheel_loads_match_what_the_model_uses(model):
    """Telemetry must report the loads the physics actually ran on.

    `wheel_loads` and `step` share one helper precisely so they cannot drift
    apart; this pins that down.
    """
    state = cornering(model, 100.0, 0.6)
    inputs = make_inputs(1)
    inputs[:, STEER_IN] = 0.6
    reported = model.wheel_loads(state, 0.0)[0]
    internal = model._wheel_loads(
        state[:, SPEED], state[:, YAW_RATE], np.zeros_like(state[:, SPEED])
    )
    np.testing.assert_allclose(reported, internal[:, 0])


def test_a_wheel_can_lift_without_breaking_anything(model):
    """Hard cornering nearly lifts a wheel, and nothing breaks when it does.

    The inside front carries a quarter of the car at rest; in a hard corner it
    should be left with a small fraction of that, and a fully lifted wheel
    (zero load) must still produce finite, non-negative results.
    """
    state = cornering(model, 100.0, 1.0)
    loads = model.wheel_loads(state)[0]
    static_front = model.params.mass * 9.81 * model.params.cg_to_rear / model.params.wheelbase
    assert loads[FRONT_LEFT] < 0.3 * (static_front / 2.0)
    assert (loads >= 0.0).all()
    assert np.isfinite(state).all()

    # Push past the point where the wheel is fully off the ground.
    extreme = cornering(with_roll(1.0), 120.0, 1.0)
    extreme_loads = with_roll(1.0).wheel_loads(extreme)[0]
    assert extreme_loads.min() == 0.0
    assert np.isfinite(extreme).all()


def test_load_transfer_costs_grip():
    """The four-wheel model must corner less hard than the two-axle one.

    Leaning on the outside tyres loses grip, because a tyre pressed harder
    grips proportionally less. If this fails, the extra wheels are doing
    nothing and the model is just a slower way to get the same answer.
    """
    car = load_car(CAR_FILE)
    bicycle = DynamicBicycle(car)
    four = FourWheelDynamic(car)
    for kmh in (60.0, 100.0):
        for steer in (0.2, 0.3):
            two_axle = abs(cornering(bicycle, kmh, steer)[0, YAW_RATE])
            per_wheel = abs(cornering(four, kmh, steer)[0, YAW_RATE])
            assert per_wheel < two_axle, f"no grip lost at {kmh:.0f} km/h, steer {steer}"


def test_without_load_sensitivity_it_matches_the_bicycle_model():
    """Load sensitivity is what makes four wheels differ from two axles.

    Peak force is proportional to load, so splitting an axle's load across two
    wheels and summing gives the same answer -- unless grip falls off with
    load. Below the point where a wheel lifts, the two models must agree
    exactly.
    """
    bicycle = without_load_sensitivity(DynamicBicycle)
    four = without_load_sensitivity(FourWheelDynamic)
    for kmh in (60.0, 100.0):
        for steer in (0.1, 0.2):
            two_axle = cornering(bicycle, kmh, steer)[0, YAW_RATE]
            per_wheel = cornering(four, kmh, steer)[0, YAW_RATE]
            assert per_wheel == pytest.approx(two_axle, abs=1e-9)


def test_roll_distribution_shifts_the_balance():
    """front_roll_fraction is the understeer knob.

    Putting more of the lateral transfer on the front axle overloads the front
    tyres first, so the car turns less for the same steering input.
    """
    front_heavy = abs(cornering(with_roll(0.8), 100.0, 0.3)[0, YAW_RATE])
    rear_heavy = abs(cornering(with_roll(0.3), 100.0, 0.3)[0, YAW_RATE])
    assert front_heavy < rear_heavy


def test_the_car_can_slide(model):
    _, peak_slip, _ = run(model, steer=1.0, throttle=0.3, state=at_speed(model, 100.0))
    assert peak_slip > np.radians(0.5)


def test_handbrake_rotates_the_car(model):
    _, _, cornering_yaw = run(
        model, steer=0.6, throttle=0.3, seconds=1.0, state=at_speed(model, 100.0)
    )
    _, _, handbrake_yaw = run(
        model, steer=0.6, throttle=0.3, handbrake=1.0, seconds=1.0, state=at_speed(model, 100.0)
    )
    assert handbrake_yaw > 1.5 * cornering_yaw


def test_a_stopped_car_does_not_rotate_or_slide(model):
    sliding, _, _ = run(
        model, steer=1.0, throttle=0.5, handbrake=1.0, seconds=1.0, state=at_speed(model, 100.0)
    )
    stopped, _, _ = run(model, seconds=30.0, state=sliding)
    assert abs(stopped[0, SPEED]) < 0.5
    assert abs(stopped[0, YAW_RATE]) < np.radians(1.0)
    assert abs(stopped[0, VY]) < 0.05


def test_idle_car_stays_put(model):
    state, _, _ = run(model, seconds=5.0)
    assert state[0, SPEED] == 0.0
    assert state[0, X] == 0.0
    assert state[0, Y] == 0.0


def test_reverse_engages_and_is_capped(model):
    state, _, _ = run(model, brake=1.0, seconds=2.0)
    assert state[0, SPEED] < 0.0
    state, _, _ = run(model, brake=1.0, seconds=20.0)
    assert state[0, SPEED] >= -model.params.max_reverse_speed - 1e-9


def test_reverse_steers_the_other_way(model):
    forward, _, _ = run(model, steer=1.0, throttle=0.3, seconds=2.0, state=at_speed(model, 20.0))
    reverse, _, _ = run(model, steer=1.0, brake=1.0, seconds=2.0)
    assert np.sign(forward[0, YAW]) == -np.sign(reverse[0, YAW])


def test_straight_line_performance_is_plausible(model):
    """The engine model is shared, so these should match the other models."""
    state = make_state(1, model.state_size)
    inputs = make_inputs(1)
    inputs[:, THROTTLE_IN] = 1.0
    t = 0.0
    while state[0, SPEED] < 100 / 3.6 and t < 20.0:
        state = model.step(state, inputs, DT)
        t += DT
    assert 2.5 < t < 5.0
    assert abs(state[0, Y]) < 1e-9
    # Straight ahead, so no lateral transfer: the wheels sit at their static
    # loads, left and right alike.
    loads = model.wheel_loads(state)[0]
    assert loads[FRONT_LEFT] == pytest.approx(loads[FRONT_RIGHT])
    assert loads[REAR_LEFT] == pytest.approx(loads[REAR_RIGHT])


def test_deterministic(model):
    a, _, _ = run(model, steer=0.3, throttle=0.7, state=at_speed(model, 60.0))
    b, _, _ = run(model, steer=0.3, throttle=0.7, state=at_speed(model, 60.0))
    np.testing.assert_array_equal(a, b)


def test_left_right_symmetry(model):
    left, _, _ = run(model, steer=0.5, throttle=0.5, state=at_speed(model, 80.0))
    right, _, _ = run(model, steer=-0.5, throttle=0.5, state=at_speed(model, 80.0))
    np.testing.assert_allclose(left[0, X], right[0, X], atol=1e-9)
    np.testing.assert_allclose(left[0, Y], -right[0, Y], atol=1e-9)
    np.testing.assert_allclose(left[0, VY], -right[0, VY], atol=1e-9)
    np.testing.assert_allclose(left[0, YAW_RATE], -right[0, YAW_RATE], atol=1e-9)


def test_batch_matches_single_cars(model):
    steers = np.array([0.3, -0.7])
    batch = at_speed(model, 80.0, n_cars=2)
    inputs = make_inputs(2)
    inputs[:, STEER_IN] = steers
    inputs[:, THROTTLE_IN] = 0.4
    for _ in range(400):
        batch = model.step(batch, inputs, DT)

    for i, steer in enumerate(steers):
        single, _, _ = run(
            model, steer=float(steer), throttle=0.4, seconds=2.0, state=at_speed(model, 80.0)
        )
        np.testing.assert_allclose(batch[i], single[0], atol=1e-9)


def test_survives_violent_input(model):
    """Mixed, rapidly changing inputs must not diverge or produce NaN."""
    state = at_speed(model, 140.0)
    for k in range(2000):
        inputs = make_inputs(1)
        inputs[:, STEER_IN] = np.sin(k / 30.0)
        inputs[:, THROTTLE_IN] = 1.0 if k % 200 < 100 else 0.0
        inputs[:, BRAKE_IN] = 1.0 if k % 300 < 60 else 0.0
        inputs[:, HANDBRAKE_IN] = 1.0 if k % 500 < 40 else 0.0
        state = model.step(state, inputs, DT)
        assert np.isfinite(state).all()
