import itertools
from pathlib import Path

import numpy as np
import pytest

from rallysim.core.config import load_car, load_sim
from rallysim.core.state import (
    BRAKE_IN,
    SPEED,
    STEER_IN,
    THROTTLE_IN,
    YAW,
    X,
    Y,
    make_inputs,
    make_state,
)
from rallysim.physics.registry import build_model
from rallysim.world.stage import (
    BLEND_STEPS,
    MIN_RADIUS,
    RUNOFF_BLEND_M,
    RUNOFF_STEPS,
    TRANSITION_TO_GRIPPY,
    _self_clearance,
    edges,
    generate,
)
from rallysim.world.surface import load_surfaces

CONFIG = Path(__file__).resolve().parents[2] / "config"
CAR_FILE = CONFIG / "cars" / "lancia_delta_s4.yaml"
SURFACE_FILE = CONFIG / "surfaces" / "default.yaml"

SEEDS = range(20)


@pytest.fixture(scope="module")
def surfaces():
    loaded = load_surfaces(SURFACE_FILE)
    return (loaded["tarmac"], loaded["gravel"])


def curvature(centreline):
    """Curvature [1/m] at every point along a centreline."""
    dx = np.gradient(centreline[:, 0])
    dy = np.gradient(centreline[:, 1])
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    return np.abs(dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)


def test_the_same_seed_gives_the_same_stage():
    """Everything downstream depends on this: a driver has to be measured on
    stages it has not seen, and those runs have to be comparable."""
    a, b = generate(42), generate(42)
    np.testing.assert_array_equal(a.centreline, b.centreline)
    np.testing.assert_array_equal(a.elevation, b.elevation)
    np.testing.assert_array_equal(a.surface_index, b.surface_index)


def test_different_seeds_give_different_stages():
    assert not np.array_equal(generate(1).centreline, generate(2).centreline)


@pytest.mark.parametrize("target", [500.0, 1000.0, 2500.0, 5000.0, 12000.0])
def test_stage_is_about_the_requested_length(target):
    """Within a few percent, and never over.

    Sections are sized relative to the target: at a fixed size a short stage
    would be one section overshooting by half again, which it did before.

    Below about 500 m the last section's leftover gets dropped rather than
    built, so a very short stage can come up a few tens of metres shy. That
    is shorter than any real rally stage, so it is not worth chasing.
    """
    for seed in range(4):
        length = generate(seed, length=target).length
        assert target * 0.94 <= length <= target * 1.02, f"seed {seed} at {target} m"


def test_a_long_stage_is_still_a_proper_stage():
    """Length must not come at the cost of rhythm or drivability."""
    stage = generate(3, length=12000.0)
    radius = 1.0 / np.maximum(curvature(stage.centreline), 1e-12)
    assert radius.min() > MIN_RADIUS * 0.8
    assert float(np.count_nonzero(radius < 60.0)) / len(radius) > 0.05
    assert float(np.count_nonzero(radius > 200.0)) / len(radius) > 0.20


@pytest.mark.parametrize("seed", SEEDS)
def test_no_corner_is_tighter_than_the_car_can_turn(seed):
    """The car physically cannot turn inside wheelbase / tan(max_steer),
    about 4.2 m. A generated stage must stay well clear of that."""
    radius = 1.0 / np.maximum(curvature(generate(seed).centreline), 1e-12)
    assert radius.min() > MIN_RADIUS * 0.8


@pytest.mark.parametrize("seed", range(20))
def test_the_road_does_not_kink(seed):
    """Curvature has to ramp, not step.

    Measured as the lateral acceleration a kink would demand in one metre of
    road, rather than as a raw curvature number: that is the thing the car
    actually cannot supply, and it does not need recalibrating if the stage
    style changes. Before transition smoothing, joining a 10 m corner onto a
    straight asked for about 60 m/s^2 instantly -- five times what the car
    has.
    """
    speed = 90.0 / 3.6
    jumps = np.abs(np.diff(curvature(generate(seed).centreline)))
    demanded = jumps.max() * speed * speed
    assert demanded < 9.81, f"a kink demands {demanded:.1f} m/s^2 in one metre"


@pytest.mark.parametrize("seed", SEEDS)
def test_the_centreline_is_continuous(seed):
    steps = np.linalg.norm(np.diff(generate(seed).centreline, axis=0), axis=1)
    assert steps.min() > 0.5
    assert steps.max() < 1.5


@pytest.mark.parametrize("seed", SEEDS)
def test_elevation_is_smooth_and_bounded(seed):
    stage = generate(seed, elevation_amplitude=18.0)
    assert np.abs(stage.elevation).max() <= 18.0 + 1e-6
    # No cliffs: a metre of road cannot climb more than a metre.
    assert np.abs(np.diff(stage.elevation)).max() < 1.0
    assert np.isfinite(stage.slope).all()
    assert np.isfinite(stage.vertical_curvature).all()


def test_flat_stages_can_be_asked_for():
    stage = generate(3, elevation_amplitude=0.0)
    assert np.all(stage.elevation == 0.0)
    assert np.all(stage.slope == 0.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_crests_are_noticeable_but_not_violent(seed):
    """A crest should lighten the car, not launch it: this model has no
    airborne state, so a stage that takes every wheel off the ground would
    simply stop making sense."""
    stage = generate(seed)
    speed = 120.0 / 3.6
    lift = 1.0 - stage.vertical_curvature.max() * speed * speed / 9.81
    assert 0.2 < lift < 0.95


def test_stages_use_every_surface_they_are_given(surfaces):
    """Every named surface appears. The stage may hold more than it was given:
    the joins between them blend through intermediate surfaces, which are
    appended after the named ones."""
    stage = generate(0, surfaces=surfaces)
    used = set(np.unique(stage.surface_index))
    assert set(range(len(surfaces))) <= used
    assert used <= set(range(len(stage.surfaces)))


def test_surfaces_come_in_runs(surfaces):
    """Surface should change a handful of times over a stage, not flicker."""
    changes = int(np.count_nonzero(np.diff(generate(0, surfaces=surfaces).surface_index)))
    assert 1 <= changes <= 30


def test_terrain_at_matches_the_arrays(surfaces):
    stage = generate(5, surfaces=surfaces)
    for index in (0, len(stage) // 3, len(stage) - 1):
        terrain = stage.terrain_at(index)
        assert terrain.surface is stage.surfaces[stage.surface_index[index]]
        assert terrain.slope == stage.slope[index]


def test_terrain_at_clamps_out_of_range():
    stage = generate(5)
    assert stage.terrain_at(-50) == stage.terrain_at(0)
    assert stage.terrain_at(len(stage) + 50) == stage.terrain_at(len(stage) - 1)


def test_windowed_lookup_finds_the_point_the_car_is_at():
    """The sandbox searches near last step's index to keep this off the O(N)
    path. It must land on the piece of road the car is actually driving.

    Not the same as agreeing with a full search: where a stage loops back on
    itself, a point can be metres from two parts of the centreline at once,
    and the full search may pick the one on the far side of a hairpin. The
    window is what makes it pick the right one.
    """
    stage = generate(0)
    rng = np.random.default_rng(0)
    for i in range(0, len(stage) - 1, 11):
        offset = rng.normal(0.0, 1.5, 2)
        x, y = stage.centreline[i] + offset
        found = stage.nearest_index(x, y, near=i)
        # Points are a metre apart, so a car sitting `d` metres off the
        # centreline can legitimately be nearest a point a few metres along
        # it -- more on a tight corner. Bound the drift by how far off it is
        # rather than by a fixed number of points.
        assert abs(found - i) <= 3.0 * np.hypot(*offset) + 2.0
        # And it really is the nearest point within the window.
        distance = np.hypot(*(stage.centreline[found] - [x, y]))
        assert distance <= np.hypot(*offset) + 1e-9


@pytest.mark.parametrize("seed", SEEDS)
def test_a_generated_stage_is_drivable(seed, surfaces):
    """Every corner must be takeable at some speed the car can reach.

    Checked as geometry rather than by driving: a forward-backward pass over
    the grip-limited speed at each point, which is the fastest any car could
    physically go. If that profile exists and never drops below a crawl, the
    stage is drivable and any failure to drive it is the driver's.
    """
    car = load_car(CAR_FILE)
    stage = generate(seed, surfaces=surfaces)
    grip = np.array(
        [
            max(car.tyre_front.friction, car.tyre_rear.friction) * 9.81 * s.grip_scale
            for s in (stage.surfaces[i] for i in stage.surface_index)
        ]
    )
    speed = np.minimum(np.sqrt(grip / np.maximum(curvature(stage.centreline), 1e-9)), 60.0)
    for i in range(1, len(speed)):  # cannot accelerate harder than the engine
        speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2 * car.max_accel))
    for i in range(len(speed) - 2, -1, -1):  # nor brake harder than the brakes
        speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2 * car.max_brake))

    assert speed.min() * 3.6 > 20.0, "a corner needs walking pace: too tight"
    assert speed.max() * 3.6 > 100.0, "nowhere to stretch the car's legs"
    assert np.isfinite(speed).all()


@pytest.mark.parametrize("seed", range(6))
def test_a_simple_driver_can_complete_a_stage(seed):
    """Drive the stage for real, not just check its geometry.

    Deliberately slow: this follows the centreline at a fraction of the
    grip-limited pace, which is well within what the stage allows but about
    all a look-ahead controller with no sense of slip can manage. Driving
    faster is a job for the real driver, not a property of the stage -- the
    geometry test above is what says the stage itself is quick enough.
    """
    car = load_car(CAR_FILE)
    sim = load_sim(CONFIG / "sim" / "default.yaml")
    model = build_model(sim, car)
    stage = generate(seed, length=1200.0)
    centre = stage.centreline

    state = make_state(1, model.state_size)
    state[0, X], state[0, Y] = centre[0]
    heading = centre[1] - centre[0]
    state[0, YAW] = np.arctan2(heading[1], heading[0])

    cap = 80.0 / 3.6
    index = 0
    for _ in range(int(300.0 / sim.physics_dt)):
        index = stage.nearest_index(float(state[0, X]), float(state[0, Y]), index)
        off_line = float(np.hypot(centre[index, 0] - state[0, X], centre[index, 1] - state[0, Y]))
        # The edge is at half the width: off_line is measured from the
        # centreline, not from the near edge.
        assert off_line < stage.width_at(index) / 2.0, f"left the road at {index} m"
        if index >= len(centre) - 10:
            return
        ahead = min(index + int(max(10.0, abs(state[0, SPEED]) * 0.9)), len(centre) - 1)
        want = np.arctan2(centre[ahead][1] - state[0, Y], centre[ahead][0] - state[0, X])
        error = np.arctan2(np.sin(want - state[0, YAW]), np.cos(want - state[0, YAW]))

        radius = 1.0 / max(float(np.max(curvature(centre[index : index + 60]))), 1e-9)
        grip = max(car.tyre_front.friction, car.tyre_rear.friction) * 9.81
        target = min(np.sqrt(0.5 * grip * radius), cap)

        inputs = make_inputs(1)
        inputs[:, STEER_IN] = np.clip(error * 2.0, -1.0, 1.0)
        gap = target - state[0, SPEED]
        inputs[:, THROTTLE_IN] = np.clip(gap * 0.5, 0.0, 1.0)
        inputs[:, BRAKE_IN] = np.clip(-gap * 0.5, 0.0, 1.0)
        state = model.step(state, inputs, sim.physics_dt, stage.terrain_at(index))

    raise AssertionError(f"ran out of time at {index} of {len(centre)} m")


@pytest.mark.parametrize("seed", SEEDS)
def test_stages_have_both_fast_and_slow_parts(seed):
    """Rhythm: an even mush of corners is valid but characterless.

    Measured as how much of the stage is tight and how much is open. Radius
    percentiles are a poor measure at the open end, because a straight has
    infinite radius and swamps them -- so count metres instead.
    """
    radius = 1.0 / np.maximum(curvature(generate(seed).centreline), 1e-12)
    tight = float(np.count_nonzero(radius < 60.0)) / len(radius)
    open_road = float(np.count_nonzero(radius > 200.0)) / len(radius)
    assert tight > 0.05, f"only {tight:.0%} of the stage is technical"
    assert open_road > 0.20, f"only {open_road:.0%} of the stage is fast"


@pytest.mark.parametrize("seed", SEEDS)
def test_the_road_never_crosses_itself(seed):
    """A stage that loops back over its own road is not a road.

    Six of the first ten seeds used to cross, one with the two halves 0.2 m
    apart: corner direction was a fair coin, so same-way corners piled up --
    runs of eight were measured -- until the heading had turned through a full
    circle, which forces a crossing.

    What guarantees this is the reject-and-redraw loop in `generate`: with the
    direction bias removed every seed here still comes out clean, so this test
    pins the redraw, not the bias.
    """
    stage = generate(seed)
    clearance = _self_clearance(stage.centreline)
    worst = float(clearance.min())
    # Against the widest point: that is where two parts of the road would
    # touch first.
    assert worst >= stage.max_width, (
        f"road comes within {worst:.1f} m of itself, narrower than its own "
        f"{stage.max_width:.1f} m width"
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_a_stage_mixes_every_kind_of_corner(seed):
    """Not just fast and slow, but the whole range in between.

    Sampling radius uniformly put most of its mass at the open end -- over
    half of every stage was a curve gentler than 200 m, barely a corner --
    so radius is drawn in log space instead. This pins the result: a stage
    has to contain hairpins, mid-range corners and open road at once.
    """
    radius = 1.0 / np.maximum(curvature(generate(seed).centreline), 1e-12)
    share = {
        "hairpin (<30 m)": float(np.count_nonzero(radius < 30.0)) / len(radius),
        "medium (30-80 m)": float(np.count_nonzero((radius >= 30.0) & (radius < 80.0)))
        / len(radius),
        "fast (80-200 m)": float(np.count_nonzero((radius >= 80.0) & (radius < 200.0)))
        / len(radius),
    }
    for band, fraction in share.items():
        assert fraction > 0.01, f"only {fraction:.1%} of the stage is {band}: {share}"


@pytest.mark.parametrize("seed", SEEDS)
def test_grip_never_jumps_at_a_surface_change(seed, surfaces):
    """The point of blending joins.

    Grip used to step straight from tarmac at 1.00 to gravel at 0.63 between
    two adjacent metres, which no road does. The blend spreads that over the
    length of the junction.
    """
    stage = generate(seed, surfaces=surfaces)
    grip = np.array([stage.surfaces[i].grip_scale for i in stage.surface_index])
    worst = float(np.abs(np.diff(grip)).max())
    assert worst < 0.15, f"grip jumps {worst:.2f} between adjacent metres"


@pytest.mark.parametrize("seed", [23, 46, 68, 80])
def test_a_join_near_the_finish_is_still_blended(seed, surfaces):
    """Seeds whose last surface change lands within a blend of the end.

    The blend used to be clamped to whatever road was left -- a metre or two
    -- which falls below the step count, so it was skipped and grip jumped
    the full 0.37 in one metre. It now runs back from the join instead. These
    four seeds are the ones out of 200 that hit the case.
    """
    stage = generate(seed, surfaces=surfaces)
    grip = np.array([stage.surfaces[i].grip_scale for i in stage.surface_index])
    worst = float(np.abs(np.diff(grip)).max())
    assert worst < 0.15, f"grip jumps {worst:.2f} near the finish"


@pytest.mark.parametrize("seed", SEEDS)
def test_a_stage_holds_only_a_handful_of_surfaces(seed, surfaces):
    """The models cache tyre parameters keyed on the Surface object, so a
    blend has to reuse a few fixed steps. Minting one per point would work
    and would quietly make that cache unbounded."""
    stage = generate(seed, surfaces=surfaces)
    assert len(stage.surfaces) <= len(surfaces) * BLEND_STEPS


@pytest.mark.parametrize("seed", SEEDS)
def test_transitions_say_where_the_surface_changes(seed, surfaces):
    stage = generate(seed, surfaces=surfaces)
    names = [s.name for s in stage.surfaces]
    for change in stage.transitions:
        assert 0 <= change.index < len(stage)
        assert change.before in names
        assert change.after in names
        assert change.before != change.after
        assert change.length > 0
    # Every recorded join is a real one, and they are in order.
    starts = [t.index for t in stage.transitions]
    assert starts == sorted(starts)


def test_gaining_grip_is_blended_over_a_longer_distance(surfaces):
    """Asymmetric on purpose. Tarmac simply ends where gravel starts, but the
    tarmac *after* a gravel junction stays coated in dragged-out gravel for a
    long way, which is the one that catches a driver out."""
    to_loose, to_grippy = [], []
    for seed in range(14):
        stage = generate(seed, surfaces=surfaces)
        by_name = {s.name: s for s in stage.surfaces}
        for change in stage.transitions:
            # Skip joins clipped by the end of the stage.
            if change.index > len(stage) - TRANSITION_TO_GRIPPY - 1:
                continue
            grippier = by_name[change.after].grip_scale > by_name[change.before].grip_scale
            (to_grippy if grippier else to_loose).append(change.length)
    assert to_loose and to_grippy, "need both directions to compare"
    assert min(to_grippy) > max(to_loose)


@pytest.mark.parametrize("seed", SEEDS)
def test_width_stays_inside_the_requested_range(seed):
    stage = generate(seed, width=(4.0, 7.5))
    assert stage.width.min() >= 4.0 - 1e-9
    assert stage.width.max() <= 7.5 + 1e-9
    assert len(stage.width) == len(stage)


@pytest.mark.parametrize("seed", SEEDS)
def test_width_actually_varies(seed):
    """The whole point: a road that goes from a lane to an open road."""
    stage = generate(seed, width=(4.0, 7.5))
    assert stage.width.max() - stage.width.min() > 1.5, "road barely changes width"


def test_a_single_width_gives_a_constant_road():
    """The regression guard for every stage written before width varied."""
    stage = generate(3, width=7.0)
    assert stage.width.min() == stage.width.max() == 7.0
    assert stage.max_width == 7.0


@pytest.mark.parametrize("seed", SEEDS)
def test_width_changes_smoothly(seed):
    """Width has to ease like curvature does, or the road edges kink."""
    steps = np.abs(np.diff(generate(seed, width=(3.5, 9.0)).width))
    assert steps.max() < 0.25, f"width jumps {steps.max():.2f} m in one metre"


@pytest.mark.parametrize("seed", SEEDS)
def test_tight_road_is_narrower_than_open_road(seed):
    """Width follows the character of the road, which is what makes a narrow
    section read as a village lane rather than as random noise."""
    stage = generate(seed, width=(3.5, 8.0))
    radius = 1.0 / np.maximum(curvature(stage.centreline), 1e-12)
    tight, open_road = radius < 60.0, radius > 200.0
    if tight.sum() < 50 or open_road.sum() < 50:
        pytest.skip("not enough of both kinds of road on this seed")
    assert stage.width[tight].mean() < stage.width[open_road].mean()


def test_edges_track_the_local_width():
    stage = generate(0, width=(4.0, 8.0))
    left, right = edges(stage)
    separation = np.linalg.norm(left - right, axis=1)
    np.testing.assert_allclose(separation, stage.width, atol=0.3)


@pytest.fixture(scope="module")
def verge():
    return load_surfaces(SURFACE_FILE)["grass"]


@pytest.mark.parametrize("seed", SEEDS)
def test_on_the_line_a_verge_changes_nothing(seed, surfaces, verge):
    """The regression guard for every caller that passes no offset: a stage
    with a verge must behave exactly as one without, until the car runs wide."""
    plain = generate(seed, surfaces=surfaces)
    with_verge = generate(seed, surfaces=surfaces, verge=verge)
    for index in (0, len(plain) // 3, len(plain) - 1):
        assert with_verge.terrain_at(index) == plain.terrain_at(index)
        assert with_verge.terrain_at(index, 0.0) == plain.terrain_at(index)


@pytest.mark.parametrize("seed", SEEDS)
def test_running_wide_puts_the_car_on_the_verge(seed, surfaces, verge):
    stage = generate(seed, surfaces=surfaces, verge=verge)
    index = len(stage) // 2
    edge = stage.width_at(index) / 2.0
    assert stage.terrain_at(index, edge - 0.05).surface.name != verge.name
    assert stage.terrain_at(index, edge + 5.0).surface.name == verge.name


@pytest.mark.parametrize("seed", SEEDS)
def test_grip_eases_onto_the_verge_rather_than_stepping(seed, surfaces, verge):
    """The boundary is crossed at speed and often sideways, so a step change
    in grip would spit the car rather than slow it."""
    stage = generate(seed, surfaces=surfaces, verge=verge)
    index = len(stage) // 2
    edge = stage.width_at(index) / 2.0
    offsets = np.linspace(0.0, edge + 2.0 * RUNOFF_BLEND_M, 80)
    grip = [stage.terrain_at(index, float(o)).surface.grip_scale for o in offsets]
    assert grip == sorted(grip, reverse=True), "grip must not rise on the way out"
    assert grip[-1] < grip[0], "the verge has to cost something"
    worst = max(abs(b - a) for a, b in itertools.pairwise(grip))
    assert worst < 0.15, f"grip steps {worst:.2f} crossing the edge"


@pytest.mark.parametrize("seed", SEEDS)
def test_a_verge_keeps_the_surface_count_bounded(seed, surfaces, verge):
    """Same cache constraint as the join blends: the models key tyre
    parameters on the Surface object, so run-off cannot mint one per offset."""
    stage = generate(seed, surfaces=surfaces, verge=verge)
    # Every road surface -- named and join blend alike -- gets its own
    # run-off chain, so the worst case is (named + join blends) * RUNOFF_STEPS
    # plus the shared verge. Measured at 49 for a two-surface stage. Bounded
    # is the only thing the tyre cache needs; the exact number is not the
    # point, so this asserts the bound rather than the measurement.
    road_surfaces = len(surfaces) * (1 + 2 * (BLEND_STEPS - 1))
    assert len(stage.surfaces) <= road_surfaces * RUNOFF_STEPS + 1
    assert len({s.name for s in stage.surfaces}) == len(stage.surfaces)


def test_without_a_verge_leaving_the_road_costs_nothing(surfaces):
    """How every stage behaved before verges existed, and still must."""
    stage = generate(0, surfaces=surfaces)
    index = len(stage) // 2
    assert stage.terrain_at(index, 50.0) == stage.terrain_at(index)
    assert stage.runoff == {}


@pytest.mark.parametrize("seed", SEEDS)
def test_the_edge_follows_the_local_width(seed, surfaces, verge):
    """The whole point of varying width: a pinch runs out of road sooner."""
    stage = generate(seed, width=(3.5, 8.0), surfaces=surfaces, verge=verge)
    narrow = int(np.argmin(stage.width))
    wide = int(np.argmax(stage.width))
    between = (stage.width[narrow] + stage.width[wide]) / 4.0
    assert stage.is_off_road(narrow, between)
    assert not stage.is_off_road(wide, between)


def test_a_join_blend_runs_off_like_the_surface_it_resembles(surfaces, verge):
    """Join blends are mapped to a named surface by grip, not by index.

    Index order would send every blend to the last named surface, because
    named surfaces come first and blends are appended after.
    """
    stage = generate(0, surfaces=surfaces, verge=verge)
    for road, chain in stage.runoff.items():
        first = stage.surfaces[chain[0]]
        # The first run-off step is a quarter of the way to the verge, so it
        # must sit between the road it came from and the verge itself.
        low, high = sorted((stage.surfaces[road].grip_scale, verge.grip_scale))
        assert low - 0.2 <= first.grip_scale <= high + 0.2


def test_edges_sit_either_side_of_the_centreline():
    stage = generate(0, width=8.0)
    left, right = edges(stage)
    assert len(left) == len(right) == len(stage)
    separation = np.linalg.norm(left - right, axis=1)
    np.testing.assert_allclose(separation, 8.0, atol=0.3)
