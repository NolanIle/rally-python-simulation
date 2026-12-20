"""Four-wheel dynamic model: the car leans on its outside tyres.

The same physics as the two-axle model in `dynamic.py`, but each axle is split
into a left and a right wheel carrying their own vertical load. Cornering
shifts weight across the car, so the inside wheels unload and the outside ones
are pressed harder -- at the limit the inside front can drop to almost nothing.

That only changes anything because tyres are load sensitive. Grip is not quite
proportional to load, so the overloaded outside tyre cannot make up for what
the unloaded inside one has lost, and a car leaning hard on two wheels has less
grip than one sitting flat on four. Without `load_sensitivity` this model would
produce exactly the same numbers as the bicycle one; see `tyre.py`.

Beyond that it is deliberately the same model, and the shared parts are meant
to be read side by side with `dynamic.py`: the same steering cap, the same
reverse-as-brake behaviour, the same low-speed blend that ends a spin.

Wheel order is front-left, front-right, rear-left, rear-right throughout.
"""

from __future__ import annotations

import numpy as np

from rallysim.core.config import CarParams
from rallysim.core.state import (
    BRAKE_IN,
    DYNAMIC_STATE_SIZE,
    HANDBRAKE_IN,
    SPEED,
    STEER,
    STEER_IN,
    THROTTLE_IN,
    VY,
    X,
    Y,
    YAW,
    YAW_RATE,
)
from rallysim.physics.terrain import FLAT, Surface, Terrain, on_surface
from rallysim.physics.tyre import TyreParams, friction_circle, lateral_force, peak_slip_angle

GRAVITY = 9.81

REVERSE_ENGAGE_SPEED = 0.2  # [m/s] below this the brake engages reverse

# Fraction of rear lateral grip lost when the handbrake is fully applied.
HANDBRAKE_GRIP_LOSS = 0.65


class FourWheelDynamic:
    state_size = DYNAMIC_STATE_SIZE

    def __init__(
        self,
        params: CarParams,
        blend_speed_low: float = 3.0,
        blend_speed_high: float = 6.0,
    ) -> None:
        self.params = params
        self.blend_speed_low = blend_speed_low
        self.blend_speed_high = blend_speed_high
        # Finding the peak is a 2000-point search, and the steering cap needs
        # it every step. There are only ever a handful of surfaces, so cache
        # per surface rather than recomputing or -- worse -- using the car's
        # nominal tyres and over-steering the car on ice.
        self._tyre_cache: dict[Surface, tuple[TyreParams, TyreParams, float]] = {}

    def _tyres_for(self, surface: Surface) -> tuple[TyreParams, TyreParams, float]:
        """Front tyre, rear tyre and front peak slip angle on this surface."""
        cached = self._tyre_cache.get(surface)
        if cached is None:
            front = on_surface(self.params.tyre_front, surface)
            rear = on_surface(self.params.tyre_rear, surface)
            cached = (front, rear, peak_slip_angle(front))
            self._tyre_cache[surface] = cached
        return cached

    def step(
        self,
        state: np.ndarray,
        inputs: np.ndarray,
        dt: float,
        terrain: Terrain = FLAT,
    ) -> np.ndarray:
        p = self.params

        steer_cmd = np.clip(inputs[:, STEER_IN], -1.0, 1.0)
        throttle = np.clip(inputs[:, THROTTLE_IN], 0.0, 1.0)
        brake = np.clip(inputs[:, BRAKE_IN], 0.0, 1.0)
        handbrake = np.clip(inputs[:, HANDBRAKE_IN], 0.0, 1.0)

        vx = state[:, SPEED]
        vy = state[:, VY]
        yaw_rate = state[:, YAW_RATE]
        speed = np.abs(vx)

        # The tyres as this surface leaves them. Everything below uses these
        # rather than the car's nominal tyres, the steering cap included: a
        # softer surface makes its best force at a larger slip angle, so more
        # lock is usable, not less. That matches how a loose surface is driven
        # -- the wheels are pointed further in because the car is sliding.
        tyre_front, tyre_rear, peak_slip = self._tyres_for(terrain.surface)

        # Full travel maps onto the angle the front tyre can use rather than
        # onto full lock; see dynamic.py for why steering past the tyre's peak
        # slip turns the car more slowly.
        grip_limit = max(tyre_front.friction, tyre_rear.friction) * GRAVITY
        usable_steer = p.wheelbase * grip_limit / np.maximum(speed, 1.0) ** 2 + 0.5 * peak_slip
        max_angle = np.minimum(usable_steer, p.max_steer)
        target = steer_cmd * max_angle
        max_change = p.steer_rate * dt
        steer = state[:, STEER] + np.clip(target - state[:, STEER], -max_change, max_change)

        # The brake doubles as reverse gear once the car has stopped.
        stopped = speed < REVERSE_ENGAGE_SPEED
        in_reverse = (vx < 0.0) | (stopped & (brake > 0.0) & (throttle <= 0.0))
        direction = np.where(in_reverse, -1.0, 1.0)

        engine_accel = np.minimum(p.max_accel, p.max_power / (p.mass * np.maximum(speed, 1.0)))
        drive = np.where(
            in_reverse,
            brake * p.max_accel * p.reverse_accel_fraction,
            throttle * engine_accel,
        )

        braking = np.where(in_reverse, throttle * p.max_brake, brake * p.max_brake)
        handbraking = handbrake * p.handbrake_decel

        # Loose surfaces drag the car back more than tarmac does.
        resistance = p.rolling_resistance + terrain.surface.rolling_resistance
        resistance += p.drag_coeff * speed * speed
        resistance += braking + handbraking

        accel_long = direction * drive - np.sign(vx) * resistance
        accel_long = np.where(stopped & (speed < 1e-9), direction * drive, accel_long)
        # Gravity along the road: a climb holds the car back, a descent pushes
        # it on, whichever way it happens to be pointing.
        accel_long = accel_long - GRAVITY * np.sin(terrain.slope)

        weight = p.mass * GRAVITY
        static_front = weight * p.cg_to_rear / p.wheelbase
        static_rear = weight * p.cg_to_front / p.wheelbase
        reference_front = static_front / 2.0
        reference_rear = static_rear / 2.0

        loads = self._wheel_loads(vx, yaw_rate, accel_long, terrain.vertical_curvature)
        load_fl, load_fr, load_rl, load_rr = loads[0], loads[1], loads[2], loads[3]

        # --- slip angles ---
        # Both wheels on an axle share a slip angle: they differ only through
        # steering geometry and track width, which this model does not carry.
        # Their *loads* differ, which is what matters here.
        vx_safe = np.maximum(speed, self.blend_speed_low)
        slip_front = np.arctan2(vy + yaw_rate * p.cg_to_front, vx_safe) - steer
        slip_rear = np.arctan2(vy - yaw_rate * p.cg_to_rear, vx_safe)

        rear_grip = 1.0 - HANDBRAKE_GRIP_LOSS * handbrake
        force_fl = lateral_force(slip_front, load_fl, tyre_front, reference_front)
        force_fr = lateral_force(slip_front, load_fr, tyre_front, reference_front)
        force_rl = lateral_force(slip_rear, load_rl * rear_grip, tyre_rear, reference_rear)
        force_rr = lateral_force(slip_rear, load_rr * rear_grip, tyre_rear, reference_rear)

        # --- longitudinal force per wheel ---
        # Drive goes through the driven axles and splits evenly left to right;
        # braking follows each wheel's load; the handbrake is rear only.
        drive_force = p.mass * direction * drive
        brake_force = p.mass * braking * np.sign(vx)
        handbrake_force = p.mass * handbraking * np.sign(vx)
        total_load = np.maximum(load_fl + load_fr + load_rl + load_rr, 1e-9)

        drive_front = drive_force * p.drive_split_front / 2.0
        drive_rear = drive_force * (1.0 - p.drive_split_front) / 2.0

        long_fl = drive_front - brake_force * load_fl / total_load
        long_fr = drive_front - brake_force * load_fr / total_load
        long_rl = drive_rear - brake_force * load_rl / total_load - handbrake_force / 2.0
        long_rr = drive_rear - brake_force * load_rr / total_load - handbrake_force / 2.0

        _, force_fl = friction_circle(long_fl, force_fl, tyre_front.friction * load_fl)
        _, force_fr = friction_circle(long_fr, force_fr, tyre_front.friction * load_fr)
        _, force_rl = friction_circle(long_rl, force_rl, tyre_rear.friction * load_rl * rear_grip)
        _, force_rr = friction_circle(long_rr, force_rr, tyre_rear.friction * load_rr * rear_grip)

        force_front = force_fl + force_fr
        force_rear = force_rl + force_rr

        accel_lat = (force_front * np.cos(steer) + force_rear) / p.mass - yaw_rate * vx
        yaw_accel = (
            p.cg_to_front * force_front * np.cos(steer) - p.cg_to_rear * force_rear
        ) / p.yaw_inertia

        vx_new = vx + (accel_long + yaw_rate * vy) * dt
        vy_new = vy + accel_lat * dt
        yaw_rate_new = yaw_rate + yaw_accel * dt

        crossed_zero = (vx * vx_new) < 0.0
        coasting_to_rest = crossed_zero & (drive <= 1e-12)
        vx_new = np.where(coasting_to_rest, 0.0, vx_new)
        vx_new = np.where(in_reverse, np.maximum(vx_new, -p.max_reverse_speed), vx_new)
        vx_new = np.where(~in_reverse, np.maximum(vx_new, 0.0), vx_new)

        # Fade out the slip at low speed, where the angles above are fiction.
        # This is also what ends a spin: a stopped car takes the kinematic yaw
        # rate, which is zero.
        speed_new = np.abs(vx_new)
        blend = np.clip(
            (speed_new - self.blend_speed_low) / (self.blend_speed_high - self.blend_speed_low),
            0.0,
            1.0,
        )
        kinematic_yaw_rate = vx_new / p.wheelbase * np.tan(steer)
        vy_new = blend * vy_new
        yaw_rate_new = blend * yaw_rate_new + (1.0 - blend) * kinematic_yaw_rate

        yaw = state[:, YAW] + yaw_rate_new * dt
        yaw = (yaw + np.pi) % (2.0 * np.pi) - np.pi
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)

        new_state = np.empty_like(state)
        new_state[:, X] = state[:, X] + (vx_new * cos_yaw - vy_new * sin_yaw) * dt
        new_state[:, Y] = state[:, Y] + (vx_new * sin_yaw + vy_new * cos_yaw) * dt
        new_state[:, YAW] = yaw
        new_state[:, SPEED] = vx_new
        new_state[:, STEER] = steer
        new_state[:, VY] = vy_new
        new_state[:, YAW_RATE] = yaw_rate_new
        return new_state

    def _wheel_loads(
        self,
        vx: np.ndarray,
        yaw_rate: np.ndarray,
        accel_long: np.ndarray,
        vertical_curvature: float = 0.0,
    ) -> np.ndarray:
        """Vertical load on each wheel [N], as (4, n_cars) front-left first.

        Weight sits where the centre of gravity puts it, then shifts fore and
        aft under acceleration and side to side in a corner. The cornering part
        uses the motion the car already has: the exact value depends on the
        tyre forces, which depend on these loads, so solving it properly would
        need iteration. At 200 Hz the one-step lag is 5 ms, and the fore-aft
        term in dynamic.py already works the same way.

        Going over a crest throws the car light and through a dip presses it
        down, which changes how much the whole car weighs against the road.
        Everything below scales with that, so the transfer caps stay honest:
        a car at half weight over a brow lifts a wheel at half the cornering
        force it normally would.
        """
        p = self.params
        # Over a crest the road falls away under the car, so it needs less than
        # its own weight to stay on the ground. Floored at zero: a car light
        # enough to leave the road just makes no force, since this model does
        # not fly.
        lift = np.maximum(1.0 - vertical_curvature * vx * vx / GRAVITY, 0.0)
        weight = p.mass * GRAVITY * lift
        static_front = weight * p.cg_to_rear / p.wheelbase
        static_rear = weight * p.cg_to_front / p.wheelbase

        # Capped so an axle cannot be pushed past empty: beyond that the car
        # would be doing a wheelie or a stoppie, which this model does not
        # represent, and letting it through would invent weight the same way
        # clamping each axle on its own would.
        long_transfer = p.mass * accel_long * p.cg_height / p.wheelbase
        long_transfer = np.clip(long_transfer, -static_rear, static_front)
        half_front = (static_front - long_transfer) / 2.0
        half_rear = (static_rear + long_transfer) / 2.0

        lat_transfer = p.mass * (yaw_rate * vx) * p.cg_height / p.track_width
        # How the sideways shift divides between the axles is the car's balance
        # knob: loading the front pair harder makes it understeer first.
        lat_front = lat_transfer * p.front_roll_fraction
        lat_rear = lat_transfer * (1.0 - p.front_roll_fraction)

        # A wheel cannot pull on the road, so once the inside one lifts the
        # whole axle load sits on the outside wheel. Cap the transfer at half
        # the axle load rather than clamping each wheel on its own: clamping
        # independently would leave the outside wheel with its inflated share
        # while the inside carries zero, inventing weight the car does not have.
        lat_front = np.clip(lat_front, -half_front, half_front)
        lat_rear = np.clip(lat_rear, -half_rear, half_rear)

        return np.stack(
            [
                half_front - lat_front,
                half_front + lat_front,
                half_rear - lat_rear,
                half_rear + lat_rear,
            ]
        )

    def wheel_loads(
        self,
        state: np.ndarray,
        accel_long: np.ndarray | float = 0.0,
        vertical_curvature: float = 0.0,
    ) -> np.ndarray:
        """Vertical load on each wheel [N], as (n_cars, 4) front-left first.

        For telemetry and tests. `accel_long` is the car's current longitudinal
        acceleration, which shifts weight fore and aft; leave it out to see the
        loads for a car that is neither accelerating nor braking.
        """
        accel = np.broadcast_to(np.asarray(accel_long, dtype=float), state[:, SPEED].shape)
        return self._wheel_loads(state[:, SPEED], state[:, YAW_RATE], accel, vertical_curvature).T
