# TODO

Roughly in dependency order: each section mostly needs the ones above it.

The vehicle model and the stage generator are both good enough to build on.
What blocks the most now is road edges: the road has a width, but nothing
happens if the car leaves it, so none of the consequences below can exist yet.
The remaining vehicle items make the car more realistic but block nothing.

## Vehicle model

- [ ] Engine and gearbox: discrete gears, a torque curve instead of a flat power
      limit, and engine braking. Right now acceleration is one smooth curve, and
      engine braking is lumped into general resistance rather than acting through
      the driven axles.
- [ ] Differentials and the 4WD centre diff, now that the torque split exists
- [ ] Tyre relaxation length (force lagging the slip angle). Tried once and it
      made the yaw response ring, so it needs doing properly or not at all.
- [ ] Suspension, pitch and roll. Needed before jumps and crests mean anything.
- [ ] Tyre wear and temperature over a stage
- [ ] Aerodynamic downforce (small at rally speeds, but cheap to add)

## World and stages

- [ ] **Road edges and what lies beyond them** (grass, gravel trap, ditch,
      trees). The road's width is cosmetic today: the car can drive any
      distance outside it and nothing changes. Everything under "Consequences
      and risk" needs this, and so does an honest measure of a driver -- the
      drive probe currently decides a run has ended by its own rule, because
      the simulation has no opinion.
- [ ] Road camber, including off-camber corners. Width now varies along a
      stage; camber is the other half of the road's shape, and needs a
      lateral gravity term in the models.
- [ ] Weather that changes during a run, so a stage dries out or worsens as it
      is driven. `wetness` in a stage file is the hook: it is one number for the
      whole stage today, and would become a per-point array. More interesting
      once there is a driver to be caught out by it.
- [ ] Obstacles: rocks, potholes, ruts, and the cut-line temptation. Needs road
      edges first -- cutting only means something once there is an inside edge
      to cut.
- [ ] Jumps. Crests already lighten the car and can lift every wheel, but it
      never leaves the ground: that needs a vertical state and a landing model,
      and pairs with suspension.

## Consequences and risk

- [ ] Leaving the road: losing time, getting stuck, terminal damage
- [ ] Punctures from hitting rocks or cutting corners
- [ ] Cumulative vehicle damage affecting handling
- [ ] Stage time, penalties, and a notion of finishing versus retiring

## Pace notes

- [ ] **Note vocabulary.** Decide the scheme first, because everything else
      depends on it: numeric severity (1-6) or descriptive (hairpin, square,
      fast), and what the numbers mean in terms of radius and entry speed.
- [ ] Corner detection: segment a stage centreline into corners and straights,
      find each corner's radius, length and direction
- [ ] Severity classification: map geometry to the chosen vocabulary. Needs a
      defensible rule, e.g. derived from the speed the car can hold through it.
- [ ] Linking notes: "into", "and", "tightens", "opens", distances between calls
- [ ] Hazards and surface changes mentioned in the notes
- [ ] Recce: one pass over the stage that produces the notes, as a real crew does
- [ ] Note timing: a call has to arrive early enough to be useful, which depends
      on the car's speed, not just distance
- [ ] Imperfect notes: the interesting case. Real notes are sometimes wrong or
      vague, and a driver has to cope.

## Driver

- [ ] Limited vision: the driver sees only a short distance ahead, and knows the
      rest of the stage solely through the notes
- [ ] Baseline algorithmic driver, as a yardstick for anything learned
- [ ] Learned driver, trained over many unseen stages
- [ ] The comparison the project is actually about: driving blind, driving with
      notes, and driving with full knowledge of the stage

## Tooling and infrastructure

- [ ] Replays: record a run and play it back, compare two runs on one stage
- [ ] Batch experiment runner with result tables and plots
- [ ] Headless mode for training, with no rendering at all
- [ ] Performance work once training starts: profile, then vectorise, move to the
      GPU, or rewrite hot paths. Python stays the main language.

## Known rough edges

- [ ] Tyre parameters are estimates tuned by feel, not measured. They give about
      1.39 g, which is plausible for Group B on tarmac, but nothing more.
- [ ] The steering cap in `dynamic.py` keeps the front tyre near its force peak.
      It works, but the 0.5 factor on peak slip was found by experiment.
- [ ] The low-speed blend band (3-6 m/s) is where hairpins happen. Stages now
      have real hairpins -- about 9% of a stage is tighter than 30 m -- so this
      is worth revisiting.
- [ ] `src/rallysim/world/test_road.py` is now dead: nothing calls
      `make_test_road` since the probe moved to generated stages. Delete it.
      (Its name also makes pytest look at it, in `src/` rather than `tests/`.)

## Measured behaviour worth knowing

Not defects, but things that were surprising once and would be surprising
again.

- Lifting off mid-corner at the grip limit swings the car to about 70 deg of
  slip before settling back under 1 deg. It looks alarming in the numbers but
  it is a transient: the car scrubs off speed sideways and recovers, and from a
  20 deg slide every steering input tested brings it back within 1.5 s. Both
  axles saturate together, so this is the whole car sliding rather than the rear
  stepping out.
- The S4 resists power-on oversteer on tarmac: full throttle only consumes about
  80% of the rear grip budget, so the friction circle barely bites. The effect
  is obvious on low grip (7 -> 17 deg of slip on gravel with rear drive), which
  is physically right rather than a tuning error.
- Damp gravel really is quicker than dry, not just nominally: driving the same
  seed at wetness 0.4 beat the dry run (169 s against 173 s). Soaked is a
  different stage altogether -- 20% slower, and the scripted driver cannot
  finish it.
- Sampling corner radius uniformly over a range puts most of the mass at the
  open end, because the range is wide. Uniform over 120-400 m left over half of
  every stage gentler than a 200 m curve. Log space is the fix, and the same
  trap applies to anything else drawn from a wide range.
- The direction bias in `_turn_direction` is a tendency, not a guarantee: with
  it removed every seed still comes out crossing-free, because `generate`
  redraws a crossing layout. It cuts rejected layouts by about a fifth over 100
  seeds. An earlier claim of 5x was wall-clock noise from the repair fallback.
- Off-road was measured against the *full* road width for a long time, when
  `cross` is distance from the centreline and the edge is at half of it. Runs
  counted as finishing with a metre of the car outside the road. Varying width
  is what exposed it; it had been wrong since the check was written.
- Anything whose colour is derived from the body colour breaks when the body
  changes. The windscreen went grey on a white car, the brake lights vanished
  on a red one, and white headlights disappeared on the Martini livery. Three
  times, same cause: give the element its own colour.
- Edge cases cluster at the ends of a stage. A surface join in the last few
  metres had its blend clamped below the step count and skipped entirely, and
  the fix for that left a one-metre gap where the road reverted. Neither
  showed up in the twenty seeds the tests cover -- both needed a 200-seed
  sweep.