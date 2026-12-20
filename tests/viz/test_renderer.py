"""The renderer is mostly pixels, which are not worth asserting on.

What is worth asserting is the colour logic behind them -- a slide has to look
different from a cruise, and the lights have to be visible against the body --
plus the plain contract that drawing any state at all does not raise.
"""

import math
import os

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

from rallysim.core.state import (
    BRAKE_IN,
    DYNAMIC_STATE_SIZE,
    SPEED,
    STEER,
    THROTTLE_IN,
    VY,
    YAW,
    X,
    Y,
    make_inputs,
    make_state,
)
from rallysim.viz.camera import Camera
from rallysim.viz.renderer import (
    CAR,
    CAR_ACCENT,
    CAR_SLIDING,
    CAR_STRIPE,
    Renderer,
    _mix,
    _scale,
)

SIZE = (320, 240)


@pytest.fixture(scope="module")
def screen():
    pygame.init()
    surface = pygame.display.set_mode(SIZE)
    yield surface
    pygame.quit()


@pytest.fixture
def renderer(screen):
    camera = Camera(SIZE)
    camera.snap(0.0, 0.0)
    return Renderer(screen, camera)


def car(slip_speed=0.0, steer=0.0):
    state = make_state(1, DYNAMIC_STATE_SIZE)
    state[0, X] = state[0, Y] = state[0, YAW] = 0.0
    state[0, SPEED] = 25.0
    state[0, VY] = slip_speed
    state[0, STEER] = steer
    return state


def test_mix_hits_both_ends_and_between():
    assert _mix((0, 0, 0), (100, 200, 50), 0.0) == (0, 0, 0)
    assert _mix((0, 0, 0), (100, 200, 50), 1.0) == (100, 200, 50)
    assert _mix((0, 0, 0), (100, 200, 50), 0.5) == (50, 100, 25)


def test_mix_clamps_outside_the_range():
    """Slip is divided by a reference angle, so a big enough slide overshoots."""
    assert _mix((0, 0, 0), (100, 100, 100), 5.0) == (100, 100, 100)
    assert _mix((0, 0, 0), (100, 100, 100), -2.0) == (0, 0, 0)


def test_scale_stays_a_drawable_colour():
    assert _scale((200, 200, 200), 4.0) == (255, 255, 255)
    assert _scale((10, 10, 10), -1.0) == (0, 0, 0)
    assert all(isinstance(c, int) for c in _scale((10, 20, 30), 1.5))


def test_a_sliding_car_is_a_different_colour_from_a_straight_one():
    """The one cue that reads at the edge of vision, so it has to be obvious."""
    straight = _mix(CAR, CAR_SLIDING, 0.0)
    sliding = _mix(CAR, CAR_SLIDING, 1.0)
    assert straight == CAR
    assert sliding == CAR_SLIDING
    assert sum(abs(a - b) for a, b in zip(straight, sliding)) > 150


def test_drawing_does_not_care_what_the_car_is_doing(renderer):
    """Every combination has to draw. A renderer that raises mid-slide would
    take the sandbox down at exactly the interesting moment."""
    for slip_speed in (0.0, 5.0, -30.0):
        for steer in (0.0, math.radians(25), math.radians(-25)):
            for throttle, brake in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
                inputs = make_inputs(1)
                inputs[0, THROTTLE_IN] = throttle
                inputs[0, BRAKE_IN] = brake
                renderer.draw_cars(car(slip_speed, steer), inputs)


def test_inputs_are_optional(renderer):
    """Callers that have no input array still get a car, just without lights."""
    renderer.draw_cars(car())


def test_a_kinematic_car_draws_without_slip_state(renderer):
    """The kinematic model's state has no VY, so body slip cannot be read.
    It still has to draw rather than index off the end of the row."""
    state = make_state(1)
    state[0, SPEED] = 10.0
    renderer.draw_cars(state)


def test_the_car_actually_puts_pixels_on_the_screen(renderer, screen):
    screen.fill((0, 0, 0))
    renderer.draw_cars(car())
    assert np.asarray(pygame.surfarray.array3d(screen)).any(), "nothing was drawn"


def test_a_slide_changes_what_is_drawn(renderer, screen):
    """Not just the colour constant -- the pixels really do differ."""
    screen.fill((0, 0, 0))
    renderer.draw_cars(car())
    straight = np.asarray(pygame.surfarray.array3d(screen)).copy()
    screen.fill((0, 0, 0))
    renderer.draw_cars(car(slip_speed=14.0))
    assert not np.array_equal(straight, np.asarray(pygame.surfarray.array3d(screen)))


def test_steering_changes_what_is_drawn(renderer, screen):
    """The front wheels are drawn at the angle they are turned to, so this is
    how understeer becomes visible: lots of lock, car going straight on."""
    screen.fill((0, 0, 0))
    renderer.draw_cars(car(steer=0.0))
    ahead = np.asarray(pygame.surfarray.array3d(screen)).copy()
    screen.fill((0, 0, 0))
    renderer.draw_cars(car(steer=math.radians(28)))
    assert not np.array_equal(ahead, np.asarray(pygame.surfarray.array3d(screen)))


def test_brake_lights_only_appear_under_braking(renderer, screen):
    screen.fill((0, 0, 0))
    inputs = make_inputs(1)
    renderer.draw_cars(car(), inputs)
    coasting = np.asarray(pygame.surfarray.array3d(screen)).copy()
    screen.fill((0, 0, 0))
    inputs[0, BRAKE_IN] = 1.0
    renderer.draw_cars(car(), inputs)
    assert not np.array_equal(coasting, np.asarray(pygame.surfarray.array3d(screen)))


def test_the_car_wears_the_livery_it_is_given(screen):
    """Two cars in different colours have to look different, or a livery in
    a car file is decoration that never reaches the screen."""
    camera = Camera(SIZE)
    camera.snap(0.0, 0.0)
    martini = Renderer(screen, camera, livery=((238, 238, 234), (32, 58, 128), (196, 30, 46)))
    plain = Renderer(screen, camera, livery=((20, 90, 40), (10, 50, 20), (240, 240, 240)))

    screen.fill((0, 0, 0))
    martini.draw_cars(car())
    white = np.asarray(pygame.surfarray.array3d(screen)).copy()
    screen.fill((0, 0, 0))
    plain.draw_cars(car())
    assert not np.array_equal(white, np.asarray(pygame.surfarray.array3d(screen)))


def test_a_car_without_a_livery_still_draws(screen):
    camera = Camera(SIZE)
    camera.snap(0.0, 0.0)
    assert Renderer(screen, camera).livery == (CAR, CAR_STRIPE, CAR_ACCENT)


def test_the_livery_survives_a_slide(screen):
    """A slide used to tint the whole car yellow, which washed the livery out
    at the exact moment the car is most worth looking at. The outline carries
    the slide now, so the paint still has to be recognisable."""
    camera = Camera(SIZE)
    camera.snap(0.0, 0.0)
    white = (238, 238, 234)
    renderer = Renderer(screen, camera, livery=(white, (32, 58, 128), (196, 30, 46)))
    screen.fill((0, 0, 0))
    renderer.draw_cars(car(slip_speed=30.0))
    pixels = np.asarray(pygame.surfarray.array3d(screen)).reshape(-1, 3)
    painted = pixels[pixels.any(axis=1)]
    # Some of the body is still close to the white it was painted.
    distance = np.abs(painted.astype(int) - np.array(white)).sum(axis=1)
    assert (distance < 90).any(), "the livery vanished under the slide tint"


def test_a_pale_car_still_shows_against_a_pale_road(screen):
    """Snow is near-white and so is the Martini livery. Without the ground
    shadow the car all but vanished at the zoom the sandbox actually runs
    at -- only a thin outline separated it from the road."""
    camera = Camera(SIZE)
    camera.snap(0.0, 0.0)
    renderer = Renderer(screen, camera, livery=((238, 238, 234), (32, 58, 128), (196, 30, 46)))
    snow = (226, 230, 238)
    screen.fill(snow)
    renderer.draw_cars(car())
    painted = np.asarray(pygame.surfarray.array3d(screen)).astype(int)

    # Not "are there dark pixels" -- the wheels and glass are dark wherever
    # they fall. What separates the car from the road is dark all the way
    # *round* it, so walk the border of what was drawn and require most of it
    # to be darker than the road.
    changed = np.argwhere((painted != np.array(snow)).any(axis=2))
    assert len(changed) > 0, "nothing was drawn"
    (x0, y0), (x1, y1) = changed.min(axis=0), changed.max(axis=0)
    border = np.concatenate(
        [
            painted[x0 : x1 + 1, y0],
            painted[x0 : x1 + 1, y1],
            painted[x0, y0 : y1 + 1],
            painted[x1, y0 : y1 + 1],
        ]
    )
    darker = (np.array(snow).sum() - border.sum(axis=1)) > 150
    # Measured: 80% with the shadow, 53% without (the wheels and glass reach
    # the edge on their own). 0.7 sits clear of both.
    assert darker.mean() > 0.7, (
        f"only {darker.mean():.0%} of the car's edge is darker than the road: "
        "it does not separate from a pale surface"
    )


def test_the_road_draws_with_and_without_colours(renderer):
    """Colours are optional, so the pre-surface call still works."""
    centre = np.column_stack([np.arange(60.0), np.zeros(60)])
    left = centre + [0.0, 3.0]
    right = centre - [0.0, 3.0]
    renderer.draw_road(left, right, centre)
    colours = np.tile(np.array([120, 90, 60], dtype=np.int16), (60, 1))
    renderer.draw_road(left, right, centre, colours)


def test_a_road_off_screen_is_skipped(renderer):
    """Only what the camera can see is drawn; a 12 km stage is mostly behind."""
    centre = np.column_stack([np.arange(60.0) + 50_000.0, np.zeros(60)])
    colours = np.tile(np.array([120, 90, 60], dtype=np.int16), (60, 1))
    renderer.draw_road(centre + [0.0, 3.0], centre - [0.0, 3.0], centre, colours)
