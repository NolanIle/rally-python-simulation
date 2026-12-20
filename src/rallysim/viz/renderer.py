"""Draws the world and cars with simple lines."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pygame

from rallysim.core.state import BRAKE_IN, STEER, THROTTLE_IN, VY, YAW, X, Y, body_slip
from rallysim.viz.camera import Camera

BACKGROUND = (24, 26, 30)
GRID = (38, 41, 47)
ROAD_EDGE = (170, 140, 100)
ROAD_CENTRE = (80, 72, 60)
# Fallback livery for a car file that does not name one. A deep body colour,
# so the lights on it have somewhere to stand out from: red lights on a red
# car are invisible, which the first attempt at this was.
CAR = (176, 48, 40)
CAR_STRIPE = (120, 30, 26)
CAR_ACCENT = (255, 206, 72)
# What the car turns into at full slide. Nothing else on screen is this
# yellow, so a slide reads instantly even at the edge of vision.
CAR_SLIDING = (255, 196, 48)
CAR_NOSE = (255, 240, 198)
WHEEL = (24, 24, 28)
# Glass is its own colour, not a shade of the body: a white car darkened
# just looks grey, which read as a hole in the roof.
GLASS = (46, 58, 78)
# Ground shadow under the car, so a pale livery still separates from a pale
# road. Dark and flat rather than soft: cheap, and enough at this scale.
SHADOW = (18, 20, 24)
BRAKE_LIGHT = (255, 86, 72)
# Warm amber rather than white, so the lamps read against a white car too.
HEADLIGHT = (255, 214, 92)

# Edges and centreline are drawn as shades of whatever the road is made of.
# Brighter than the surface for the edge so it reads on dark tarmac, darker
# for the centreline so it reads on snow -- one pair of factors works for
# both because every surface sits between the two.
EDGE_CONTRAST = 1.45
CENTRE_CONTRAST = 0.72


def _scale(colour: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, round(c * factor))) for c in colour)


def _mix(
    first: tuple[int, int, int], second: tuple[int, int, int], fraction: float
) -> tuple[int, int, int]:
    f = max(0.0, min(1.0, fraction))
    return tuple(round(a + (b - a) * f) for a, b in zip(first, second))


class Renderer:
    def __init__(
        self,
        screen: pygame.Surface,
        camera: Camera,
        car_length: float = 4.0,
        car_width: float = 1.8,
        grid_spacing: float = 10.0,
        livery: tuple[tuple[int, int, int], ...] | None = None,
    ) -> None:
        self.screen = screen
        self.camera = camera
        self.car_length = car_length
        self.car_width = car_width
        self.grid_spacing = grid_spacing
        self.livery = tuple(livery) if livery else (CAR, CAR_STRIPE, CAR_ACCENT)

    def draw_background(self) -> None:
        self.screen.fill(BACKGROUND)
        cam, g = self.camera, self.grid_spacing
        half_w, half_h = cam.view_half_extent()

        x = math.floor((cam.cx - half_w) / g) * g
        while x <= cam.cx + half_w:
            pygame.draw.line(
                self.screen,
                GRID,
                cam.to_screen(x, cam.cy - half_h),
                cam.to_screen(x, cam.cy + half_h),
            )
            x += g
        y = math.floor((cam.cy - half_h) / g) * g
        while y <= cam.cy + half_h:
            pygame.draw.line(
                self.screen,
                GRID,
                cam.to_screen(cam.cx - half_w, y),
                cam.to_screen(cam.cx + half_w, y),
            )
            y += g

    def draw_road(
        self,
        left: np.ndarray,
        right: np.ndarray,
        centre: np.ndarray,
        colours: np.ndarray | None = None,
        verge: np.ndarray | None = None,
        verge_edges: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Draw the road, surfaced if per-point colours are given.

        `colours` is an (N, 3) array, one RGB per centreline point. Without it
        the road is drawn as bare edge lines, which is what every caller got
        before surfaces had a colour.

        `verge` and `verge_edges` draw what lies beyond the road, as a wider
        band underneath it. Both optional: a stage with no verge is drawn
        exactly as before.
        """
        cam = self.camera
        if colours is None:
            pygame.draw.lines(self.screen, ROAD_CENTRE, False, cam.to_screen_many(centre), 1)
            pygame.draw.lines(self.screen, ROAD_EDGE, False, cam.to_screen_many(left), 2)
            pygame.draw.lines(self.screen, ROAD_EDGE, False, cam.to_screen_many(right), 2)
            return

        # The verge first, as a wider band underneath, so the road is drawn
        # on top of it and the edge of the road is where the colour changes.
        if verge is not None and verge_edges is not None:
            far_left, far_right = verge_edges
            self._draw_surface(far_left, far_right, verge)

        self._draw_surface(left, right, colours)
        # Edges and centreline take their colour from the surface rather than
        # a fixed tan, which read as mud against snow and ice.
        self._draw_edge(left, colours, EDGE_CONTRAST, 2)
        self._draw_edge(right, colours, EDGE_CONTRAST, 2)
        self._draw_edge(centre, colours, CENTRE_CONTRAST, 1)

    def _draw_edge(
        self, points: np.ndarray, colours: np.ndarray, contrast: float, thickness: int
    ) -> None:
        """A line that stays visible on any surface, light or dark."""
        shade = np.clip(colours.astype(np.int16) * contrast, 0, 255).astype(np.int16)
        cam = self.camera
        half_w, half_h = cam.view_half_extent()
        margin = max(half_w, half_h) + 50.0
        near = (np.abs(points[:, 0] - cam.cx) < margin) & (np.abs(points[:, 1] - cam.cy) < margin)
        if not near.any():
            return
        first, last = int(np.argmax(near)), len(near) - int(np.argmax(near[::-1]))
        visible = slice(max(0, first - 1), min(len(points), last + 1))
        changes = np.any(np.diff(shade[visible], axis=0) != 0, axis=1)
        starts = [0, *(np.flatnonzero(changes) + 1).tolist(), len(shade[visible]) - 1]
        screen = cam.to_screen_many(points[visible])
        band = shade[visible]
        for a, b in itertools.pairwise(starts):
            if b > a and len(screen[a : b + 1]) >= 2:
                pygame.draw.lines(
                    self.screen, tuple(int(c) for c in band[a]), False, screen[a : b + 1], thickness
                )

    def _draw_surface(self, left: np.ndarray, right: np.ndarray, colours: np.ndarray) -> None:
        """Fill the road as a strip of quads, one per run of equal colour.

        Drawing a quad per metre would be thousands of polygons a frame. Runs
        of identical colour become a single quad instead, so a stage is a
        handful of polygons except across a blended join, where the colour
        changes every few metres by design.
        """
        cam = self.camera
        # Only what is on screen: a 12 km stage is mostly behind the camera.
        half_w, half_h = cam.view_half_extent()
        margin = max(half_w, half_h) + 50.0
        near = (np.abs(left[:, 0] - cam.cx) < margin) & (np.abs(left[:, 1] - cam.cy) < margin)
        if not near.any():
            return
        first, last = int(np.argmax(near)), len(near) - int(np.argmax(near[::-1]))
        visible = slice(max(0, first - 1), min(len(left), last + 1))

        changes = np.any(np.diff(colours[visible], axis=0) != 0, axis=1)
        starts = [0, *(np.flatnonzero(changes) + 1).tolist(), len(colours[visible]) - 1]
        screen_left = cam.to_screen_many(left[visible])
        screen_right = cam.to_screen_many(right[visible])
        band = colours[visible]
        for a, b in itertools.pairwise(starts):
            if b <= a:
                continue
            polygon = [*screen_left[a : b + 1], *screen_right[a : b + 1][::-1]]
            if len(polygon) >= 3:
                pygame.draw.polygon(self.screen, tuple(int(c) for c in band[a]), polygon)

    def draw_cars(self, state: np.ndarray, inputs: np.ndarray | None = None) -> None:
        for i, row in enumerate(state):
            command = inputs[i] if inputs is not None and i < len(inputs) else None
            self._draw_car(row, command)

    def _draw_car(self, row: np.ndarray, command: np.ndarray | None) -> None:
        """Draw one car, showing what it is doing rather than only where it is.

        The body is filled and tinted by how far it is sliding, the wheels are
        drawn at their actual steering angle, and the lights say whether the
        driver is on the power or the brakes. All of it is state the sim
        already tracks and the telemetry panel already prints -- this just
        puts it where the eye is, which for a slide is the only way to read
        it as it happens rather than after.
        """
        x, y, yaw = float(row[X]), float(row[Y]), float(row[YAW])
        c, s = math.cos(yaw), math.sin(yaw)
        hl, hw = self.car_length / 2, self.car_width / 2

        def place(px: float, py: float) -> tuple[float, float]:
            return self.camera.to_screen(x + px * c - py * s, y + px * s + py * c)

        # Sideways is the thing worth seeing at a glance. Tinting the whole
        # car towards yellow said it loudly but washed the livery out at the
        # exact moment the car is most worth looking at, so the paint only
        # warms a little and a glowing outline carries the rest.
        slip = abs(body_slip(row)) if len(row) > VY else 0.0
        heat = min(1.0, slip / math.radians(25.0))
        body, stripe_colour, accent = (_mix(c, CAR_SLIDING, heat * 0.3) for c in self.livery)

        # A dark ground shadow, slightly larger than the car and drawn under
        # everything. Without it a pale livery on snow is nearly invisible at
        # the zoom the sandbox actually runs at -- only a thin outline
        # separated the Martini car from the road.
        pygame.draw.polygon(
            self.screen,
            SHADOW,
            [
                place(hl * 1.10, hw * 1.25),
                place(hl * 1.10, -hw * 1.25),
                place(-hl * 1.10, -hw * 1.25),
                place(-hl * 1.10, hw * 1.25),
            ],
        )

        # Wheels at the angle they are actually turned to, which makes
        # understeer visible: lots of lock, car going straight on.
        steer = float(row[STEER])
        for along, angle in ((hl * 0.62, steer), (-hl * 0.62, 0.0)):
            wc, ws = math.cos(angle), math.sin(angle)
            # Outside the shell, not under it: tucked in, a turned front wheel
            # disappears beneath the body and the steering angle -- half the
            # reason for drawing wheels at all -- cannot be seen.
            for side in (hw * 1.16, -hw * 1.16):
                # Corners of the wheel in its own frame, rotated by the
                # steering angle and then placed on the car. Listed in order
                # around the rectangle -- interleaving them draws a bowtie.
                tread = [
                    place(along + dx * wc - dy * ws, side + dx * ws + dy * wc)
                    for dx, dy in ((0.42, 0.13), (0.42, -0.13), (-0.42, -0.13), (-0.42, 0.13))
                ]
                pygame.draw.polygon(self.screen, WHEEL, tread)

        # A tapered shell rather than a rectangle, so which end is the front
        # is obvious from the silhouette alone and does not need a marker
        # line competing with the lights.
        shell = [
            place(hl, hw * 0.62),
            place(hl * 0.82, hw),
            place(-hl * 0.88, hw),
            place(-hl, hw * 0.74),
            place(-hl, -hw * 0.74),
            place(-hl * 0.88, -hw),
            place(hl * 0.82, -hw),
            place(hl, -hw * 0.62),
        ]
        pygame.draw.polygon(self.screen, body, shell)

        # The livery stripes, swept front-to-back along the car as Martini's
        # are, and mirrored so both flanks carry them. Drawn before the
        # outline so the outline tidies their ends.
        for mirror in (1.0, -1.0):
            for offset, colour, thickness in (
                (0.26, accent, 2),
                (0.48, stripe_colour, 3),
                (0.70, stripe_colour, 2),
            ):
                pygame.draw.lines(
                    self.screen,
                    colour,
                    False,
                    [
                        place(hl * 0.92, mirror * hw * (offset - 0.18)),
                        place(hl * 0.10, mirror * hw * offset),
                        place(-hl * 0.95, mirror * hw * (offset + 0.18)),
                    ],
                    thickness,
                )

        # The outline carries the slide: dark when settled, a hot glowing
        # edge when the car is right out of shape. Thickening it as well as
        # brightening it means it still reads on a small or distant car.
        pygame.draw.polygon(
            self.screen,
            _mix(_scale(body, 0.45), CAR_SLIDING, heat),
            shell,
            2 + round(2 * heat),
        )
        # Glass, so the car reads as a car at a glance. A fixed dark blue
        # rather than a shade of the body: darkening a white car just gives
        # grey, which looked like a hole in the roof.
        pygame.draw.polygon(
            self.screen,
            _mix(GLASS, CAR_SLIDING, heat * 0.5),
            [
                place(hl * 0.10, hw * 0.60),
                place(-hl * 0.26, hw * 0.66),
                place(-hl * 0.26, -hw * 0.66),
                place(hl * 0.10, -hw * 0.60),
            ],
        )

        # Lights sit just *outside* the shell rather than on it, so they stay
        # readable whatever the body has been tinted to. Brightness tracks how
        # hard the pedal is down, so a trailed brake looks different from a
        # stamp on it.
        if command is not None:
            throttle, brake = float(command[THROTTLE_IN]), float(command[BRAKE_IN])
            if brake > 0.02:
                lamp = _mix(_scale(BRAKE_LIGHT, 0.45), BRAKE_LIGHT, brake)
                for side in (hw * 0.62, -hw * 0.62):
                    pygame.draw.line(self.screen, lamp, place(-hl, side), place(-hl - 0.5, side), 3)
            if throttle > 0.02:
                lamp = _mix(_scale(HEADLIGHT, 0.5), HEADLIGHT, throttle)
                for side in (hw * 0.62, -hw * 0.62):
                    pygame.draw.line(self.screen, lamp, place(hl, side), place(hl + 0.5, side), 3)
