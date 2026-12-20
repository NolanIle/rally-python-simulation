"""Driving sandbox: drive the car yourself on a generated stage.

Controls: gamepad (left stick, triggers) or arrows / WASD.
R resets, mouse wheel zooms, Esc quits.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pygame

from rallysim.core.config import load_car, load_sim
from rallysim.core.state import (
    BRAKE_IN,
    HANDBRAKE_IN,
    SPEED,
    STEER,
    THROTTLE_IN,
    YAW,
    YAW_RATE,
    X,
    Y,
    body_slip,
    make_state,
)
from rallysim.physics.model import VehicleModel
from rallysim.physics.registry import build_model
from rallysim.viz.camera import Camera
from rallysim.viz.input import InputHandler
from rallysim.viz.renderer import Renderer
from rallysim.viz.telemetry import TelemetryPanel
from rallysim.world.stage import edges, generate, surface_colours, verge_colours
from rallysim.world.stage_config import load_stage

# src/rallysim/apps/sandbox.py -> repository root is three levels up
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CAR = ROOT / "config" / "cars" / "lancia_delta_s4.yaml"
DEFAULT_SIM = ROOT / "config" / "sim" / "default.yaml"
DEFAULT_SURFACES = ROOT / "config" / "surfaces" / "default.yaml"
DEFAULT_STAGE = ROOT / "config" / "stages" / "default.yaml"

MAX_STEPS_PER_FRAME = 20  # avoid a spiral of death if a frame is very slow
# How wide a strip of verge to draw either side. Cosmetic: the verge itself
# goes on forever as far as the physics is concerned.
VERGE_DRAW_M = 6.0
SCREEN_SIZE = (1280, 800)


def initial_state(model: VehicleModel, centreline: np.ndarray) -> np.ndarray:
    state = make_state(1, model.state_size)
    state[0, X], state[0, Y] = centreline[0]
    direction = centreline[1] - centreline[0]
    state[0, YAW] = math.atan2(direction[1], direction[0])
    return state


def run(
    car: Path | None = None,
    sim: Path | None = None,
    stage_file: Path | None = None,
    seed: int | None = None,
) -> None:
    params = load_car(car or DEFAULT_CAR)
    sim_params = load_sim(sim or DEFAULT_SIM)
    model = build_model(sim_params, params)
    physics_dt = sim_params.physics_dt

    # --seed overrides the file: the common case is the same conditions on a
    # road you have not seen.
    settings = load_stage(stage_file or DEFAULT_STAGE, DEFAULT_SURFACES)
    stage = generate(
        seed if seed is not None else settings.seed,
        length=settings.length,
        width=settings.width,
        surfaces=settings.surfaces,
        elevation_amplitude=settings.elevation_amplitude,
        verge=settings.verge,
    )
    centreline = stage.centreline
    left, right = edges(stage)
    road_colours = surface_colours(stage)
    # A band of verge either side, so the road edge is a visible boundary
    # rather than two lines. VERGE_DRAW_M is how much of it to show, not how
    # far it extends -- beyond the road it is verge all the way out.
    verge_shades = verge_colours(stage)
    verge_edges = edges(stage, out=VERGE_DRAW_M) if verge_shades is not None else None

    pygame.init()
    screen = pygame.display.set_mode(SCREEN_SIZE)
    pygame.display.set_caption(f"Rally sandbox - {params.name}")
    clock = pygame.time.Clock()
    camera = Camera(SCREEN_SIZE)
    renderer = Renderer(screen, camera, livery=params.livery)
    telemetry = TelemetryPanel(pygame.font.SysFont("monospace", 16))
    controls = InputHandler()

    state = initial_state(model, centreline)
    camera.snap(state[0, X], state[0, Y])
    accumulator = 0.0
    sim_time = 0.0
    # Where on the stage the car is. Kept between steps so the lookup can
    # search around last step's answer instead of the whole centreline, and
    # between frames because a frame short enough to run no physics step at
    # all still has to draw the telemetry.
    road_index = 0
    off_line = 0.0
    running = True

    while running:
        frame_dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            controls.handle_event(event)
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    state = initial_state(model, centreline)
                    camera.snap(state[0, X], state[0, Y])
                    sim_time = 0.0
                    road_index = 0
            elif event.type == pygame.MOUSEWHEEL:
                camera.zoom(1.1**event.y)

        # Physics runs at a fixed step so it behaves the same at any frame rate.
        # A long frame (a stall, or dragging the window) is clamped rather than
        # simulated in full, and if even that needs more steps than the budget
        # the leftover time is dropped: the clock slips, but the loop recovers
        # instead of falling further behind every frame.
        inputs = controls.read(frame_dt)
        accumulator += min(frame_dt, 0.25)
        steps = 0
        while accumulator >= physics_dt and steps < MAX_STEPS_PER_FRAME:
            road_index = stage.nearest_index(state[0, X], state[0, Y], road_index)
            # How far off the line the car is, so the terrain lookup can hand
            # back verge instead of road once it has run wide.
            off_line = math.hypot(
                centreline[road_index, 0] - state[0, X],
                centreline[road_index, 1] - state[0, Y],
            )
            state = model.step(state, inputs, physics_dt, stage.terrain_at(road_index, off_line))
            accumulator -= physics_dt
            sim_time += physics_dt
            steps += 1
        if steps == MAX_STEPS_PER_FRAME:
            accumulator = 0.0

        camera.follow(state[0, X], state[0, Y], frame_dt)
        renderer.draw_background()
        renderer.draw_road(left, right, centreline, road_colours, verge_shades, verge_edges)
        renderer.draw_cars(state, inputs)
        lines = [
            ("input", controls.source),
            ("model", sim_params.model),
            ("speed", f"{state[0, SPEED] * 3.6:6.1f} km/h"),
            ("steer", f"{math.degrees(state[0, STEER]):6.1f} deg"),
            ("throttle", f"{inputs[0, THROTTLE_IN]:6.2f}"),
            ("brake", f"{inputs[0, BRAKE_IN]:6.2f}"),
            ("handbrake", f"{inputs[0, HANDBRAKE_IN]:6.2f}"),
        ]
        # Only models that let the car slide carry these, so show them when
        # present rather than assuming the state layout.
        if model.state_size > YAW_RATE:
            lines.extend(
                [
                    ("slip", f"{math.degrees(body_slip(state[0])):6.1f} deg"),
                    ("yaw rate", f"{math.degrees(state[0, YAW_RATE]):6.1f} deg/s"),
                ]
            )
        terrain = stage.terrain_at(road_index, off_line)
        lines.extend(
            [
                ("surface", terrain.surface.name),
                ("wetness", f"{settings.wetness:6.2f}"),
                ("width", f"{stage.width_at(road_index):6.1f} m"),
                (
                    "line",
                    f"{off_line:6.2f} m"
                    + (" OFF" if stage.is_off_road(road_index, off_line) else ""),
                ),
                ("gradient", f"{100 * math.tan(terrain.slope):6.1f} %"),
                ("distance", f"{road_index:6d} / {int(stage.length)} m"),
                ("time", f"{sim_time:6.1f} s"),
                ("fps", f"{clock.get_fps():6.1f}"),
            ]
        )
        telemetry.draw(screen, lines)
        pygame.display.flip()

    pygame.quit()
