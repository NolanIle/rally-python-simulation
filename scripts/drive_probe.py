"""Drive the real sandbox with scripted keyboard input and report the feel."""

import json
import os
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
from pathlib import Path

import numpy as np
import pygame

STAGE = sys.argv[1]
TAG = sys.argv[2]
SHOT_AT = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else []
# Generous: a 4 km snow stage on ice is slow, and a run that is still moving
# should be judged on its time rather than cut off by the harness.
TIME_LIMIT = 900.0

from rallysim.core.state import SPEED, YAW, X, Y, body_slip
from rallysim.world.stage import generate
from rallysim.world.stage_config import load_stage

settings = load_stage(STAGE, "config/surfaces/default.yaml")
stage = generate(
    settings.seed,
    length=settings.length,
    width=settings.width,
    surfaces=settings.surfaces,
    elevation_amplitude=settings.elevation_amplitude,
    verge=settings.verge,
)
C = stage.centreline

held, now, log = set(), {"t": 0.0}, []
seen = set()
prev = {"err": 0.0}
ended = {"reason": "still running"}
excursions = []
shots = []


class Keys:
    def __getitem__(self, k):
        return k in held


class Clock:
    def tick(self, fps=0):
        now["t"] += 1 / 60
        return 17

    def get_fps(self):
        return 60.0


pygame.time.Clock = Clock
pygame.key.get_pressed = lambda: Keys()

ref = {}
import rallysim.physics.registry as reg

_build = reg.build_model


def build(sim, car):
    m = _build(sim, car)
    inner = m.step

    def step(st, inp, dt, terrain=None):
        out = inner(st, inp, dt, terrain) if terrain is not None else inner(st, inp, dt)
        ref["s"] = out
        return out

    m.step = step
    return m


reg.build_model = build
import rallysim.apps.sandbox as sb

sb.build_model = build

idx = {"i": 0}
real_flip = pygame.display.flip


def flip():
    s = ref.get("s")
    if s is None:
        return real_flip()
    t = now["t"]
    x, y, yaw, v = s[0, X], s[0, Y], s[0, YAW], s[0, SPEED]
    idx["i"] = stage.nearest_index(float(x), float(y), idx["i"])
    i = idx["i"]
    cross = float(np.hypot(C[i, 0] - x, C[i, 1] - y))

    # A driver: aim at a point ahead, and slow for what is coming.
    look = min(i + int(max(12.0, abs(v) * 1.1)), len(C) - 1)
    want = np.arctan2(C[look][1] - y, C[look][0] - x)
    err = np.arctan2(np.sin(want - yaw), np.cos(want - yaw))
    held.clear()
    # Anticipate: the steering command ramps, so react to where the error is
    # heading, not only where it is. Without this the driver keeps full lock
    # through a corner exit and steers itself off the following straight.
    trend = err - prev["err"]
    prev["err"] = err
    aim = err + trend * 25.0
    if aim > 0.03:
        held.add(pygame.K_LEFT)
    elif aim < -0.03:
        held.add(pygame.K_RIGHT)

    terrain = stage.terrain_at(i, cross)
    grip = 13.2 * terrain.surface.grip_scale

    # Brake for the tightest corner in the next 70 m, not for the point the
    # car happens to be on. The window is fixed rather than scaled by speed:
    # scaling it lets speed justify more speed, and taking the max over a
    # longer window makes a distant hairpin force a crawl far too early.
    # Both were tried and both drove worse.
    j0, j1 = min(i + 5, len(C) - 1), min(i + 70, len(C) - 1)
    if j1 > j0 + 4:
        seg = C[j0:j1]
        dx, dy = np.gradient(seg[:, 0]), np.gradient(seg[:, 1])
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        k = float(
            np.nanmax(np.abs(dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9))
        )
    else:
        k = 0.0
    # Straights are not free: only go as fast as can be shed within the
    # look-ahead, since the driver cannot plan for a corner it has not seen.
    # On snow that is a far lower number than on tarmac.
    straight_cap = np.sqrt(2.0 * 0.65 * grip * 70.0)
    target = np.sqrt(0.65 * grip / k) if k > 1e-4 else straight_cap
    target = float(np.clip(target, 6.0, min(40.0, straight_cap)))
    # Do not accelerate out of a corner the car is still in. The target comes
    # from the road *ahead*, so as soon as a corner exit comes into view the
    # controller sees a straight and floors it -- while the car is still 12 deg
    # off line and running out of road. Traced exactly that on snow at 1500 m:
    # 25 km/h to 64 km/h over 40 m, straight off a road 8.75 m wide.
    settled = min(1.0, max(0.0, (0.26 - abs(err)) / 0.17))
    target = 6.0 + (target - 6.0) * settled
    if v < target - 1.0:
        held.add(pygame.K_UP)
    elif v > target + 1.0:
        held.add(pygame.K_DOWN)

    half = stage.width_at(i) / 2.0
    off = stage.is_off_road(i, cross)
    log.append(
        (
            t,
            v * 3.6,
            cross,
            abs(np.degrees(body_slip(s[0]))),
            terrain.surface.name,
            100 * np.tan(terrain.slope),
            i,
            half - cross,  # margin to the road edge; negative means off
        )
    )
    if i % 20 == 0 and i not in seen:
        seen.add(i)
        steer = "L" if pygame.K_LEFT in held else ("R" if pygame.K_RIGHT in held else "-")
        print(
            f"  {i:4d} m  {v * 3.6:6.1f} km/h  tgt {target * 3.6:6.1f}  cross {cross:5.2f}  "
            f"road {2 * half:4.1f} margin {half - cross:5.2f}  "
            f"slip {np.degrees(body_slip(s[0])):6.1f}  err {np.degrees(err):6.1f}  {steer}",
            flush=True,
        )
    for mark in SHOT_AT:
        if abs(t - mark) < 1 / 110 and mark not in shots:
            shots.append(mark)
            pygame.image.save(pygame.display.get_surface(), f".shots/{TAG}_{mark:.0f}.png")
    # Going off no longer ends the run: the verge costs grip and a lot of
    # speed, and a driver is judged on the time that costs rather than on a
    # single excursion. Whether the car is off is the stage's call, not this
    # script's -- that rule lived here once and was wrong by a factor of two.
    if off:
        if not excursions or excursions[-1][1] < i - 5:
            excursions.append([i, i])
        else:
            excursions[-1][1] = i
    if t > TIME_LIMIT or i >= len(C) - 10:
        ended["reason"] = (
            "reached the finish" if i >= len(C) - 10 else f"ran out of time at {i} m of {len(C)}"
        )
        pygame.event.post(pygame.event.Event(pygame.QUIT))
    real_flip()


pygame.display.flip = flip

sb.run(stage_file=Path(STAGE))

a = np.array([(r[0], r[1], r[2], r[3], r[5], r[6], r[7]) for r in log])
a = a[60:] if len(a) > 120 else a
finished = idx["i"] >= len(C) - 10
print(
    json.dumps(
        {
            "tag": TAG,
            "finished": bool(finished),
            "progress": float(idx["i"] / len(C)),
            "length": float(stage.length),
            "time": float(a[-1, 0]),
            "mean_kmh": float(a[:, 1].mean()),
            "max_kmh": float(a[:, 1].max()),
            "mean_cross": float(a[:, 2].mean()),
            "max_cross": float(a[:, 2].max()),
            "mean_slip": float(a[:, 3].mean()),
            "max_slip": float(a[:, 3].max()),
            "min_grade": float(a[:, 4].min()),
            "max_grade": float(a[:, 4].max()),
            "surfaces": sorted({r[4] for r in log}),
            "reason": ended["reason"],
            "excursions": len(excursions),
            "metres_off": sum(stop - start + 1 for start, stop in excursions),
            "worst_margin": float(a[:, 6].min()),
            "worst_margin_at": int(a[int(np.argmin(a[:, 6])), 5]),
        }
    )
)
