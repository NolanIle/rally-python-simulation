# TODO

Roughly in dependency order: each section mostly needs the ones above it.

## Vehicle model

- [ ] **Drivetrain torque split.** The friction circle currently divides
      longitudinal force 50/50 between the axles whatever the drivetrain, so
      throttle takes grip from the front as much as the rear. Power-on oversteer
      barely exists (3.5 deg of slip at full throttle), lifting off snaps the car
      sideways (2.9 -> 67.8 deg), and trail braking does almost nothing (0.1 deg).
      Needs a `drive_split_front` per car (~0.3 for the 4WD S4), with braking
      still shared. This is the next thing to do.
- [ ] Engine and gearbox: discrete gears, a torque curve instead of a flat power
      limit, and engine braking. Right now acceleration is one smooth curve.
- [ ] Differentials and the 4WD centre diff, once the torque split exists
- [ ] Four-wheel model with lateral load transfer, so the inside wheels unload
      and the car leans on its outside tyres
- [ ] Tyre relaxation length (force lagging the slip angle). Tried once and it
      made the yaw response ring, so it needs doing properly or not at all.
- [ ] Suspension, pitch and roll. Needed before jumps and crests mean anything.
- [ ] Tyre wear and temperature over a stage
- [ ] Aerodynamic downforce (small at rally speeds, but cheap to add)

## World and stages

- [ ] **Stage generator.** Random but repeatable from a seed: corners of varying
      severity, straights, and the junctions between them. The current road is a
      hand-written list of segments in `world/test_road.py`.
- [ ] Elevation: climbs, descents, crests. Needs at least a vertical load term in
      the vehicle model to matter, so it pairs with suspension.
- [ ] Road surface types (tarmac, gravel, snow, mud) as named tyre parameter
      sets, varying along a stage. The tyre block is already per-axle, so this is
      mostly configuration plus a lookup by position.
- [ ] Surface condition and weather: wet, dry, ice. Scales tyre friction and
      changes how quickly grip returns.
- [ ] Road width and camber, including off-camber corners
- [ ] Obstacles: rocks, potholes, ruts, and the cut-line temptation
- [ ] Road edges and what lies beyond them (grass, gravel trap, ditch, trees)
- [ ] Stage validation: a generated stage must be drivable, not a hairpin the car
      physically cannot take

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
- [ ] Centre-of-gravity height is hardcoded at 0.45 m in `dynamic.py`
- [ ] The low-speed blend band (3-6 m/s) is where hairpins happen; worth
      revisiting once stages have proper hairpins
- [ ] `test_road.py` is a placeholder and should go once the generator exists