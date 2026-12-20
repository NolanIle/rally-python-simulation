# rallysim

A rally driving simulation sandbox. Vehicle physics in Python, real-time
visualisation with pygame-ce.

Status: early. The car is simulated with tyre slip angles and per-wheel load,
so it slides, drifts and leans on its outside tyres, and it drives on
generated stages with hills and changing surfaces. Pace notes and the
autonomous driver are still to come. See [TODO.md](TODO.md).

Three vehicle models are selectable in a sim config (see `config/sim/`):

| `model:` | |
| --- | --- |
| `dynamic4` | four wheels, each with its own load. The default. |
| `dynamic` | two axles; slides and drifts, but no side-to-side weight transfer |
| `kinematic` | no tyres, no slip. Simple and always stable, but cannot drift. |

## Requirements

- Linux (developed on Ubuntu 24.04)
- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/) for dependency management

Install uv if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Setup

```bash
uv sync --extra dev
```

That creates `.venv/`, installs everything from `uv.lock`, and installs
`rallysim` itself in editable mode — edits under `src/` take effect immediately
with no reinstall.

Dependency versions are pinned in `uv.lock`, so this gives the same environment
on any machine. There is no need to activate the venv manually; `uv run` handles
it.

## Running

### Drive the car

```bash
uv run rally sandbox
```

Drives a generated stage: corners, hills and changing surfaces. Pick a car, a
simulation config, a stage, or any combination:

```bash
uv run rally sandbox --car config/cars/lancia_delta_s4.yaml
uv run rally sandbox --sim config/sim/kinematic.yaml      # compare the models
uv run rally sandbox --stage config/stages/snow.yaml      # somewhere colder
uv run rally sandbox --seed 42                            # a road you have not seen
```

### Stages

Stages are generated, not drawn. **The same seed always gives the same stage**,
so a run can be repeated exactly and two runs compared; `--seed N` picks a
different one without touching the stage file. A stage has sections — fast,
flowing, technical — rather than an even mush of corners, so it has a shape you
can learn.

Three are shipped: `default.yaml` (tarmac and gravel, dry), `gravel_wet.yaml`
and `snow.yaml`. Copy one to make your own.

A stage's width varies along it: twisty sections narrow to a single-track
lane, fast ones open out, and the odd bridge or gateway pinches tighter still.
`width_m` takes either one number for a road of constant width or
`[narrow, wide]` for one that varies. Where one surface meets another the join
is blended rather than abrupt, and asymmetrically — coming back onto tarmac
takes three times longer to clear than dropping onto gravel, because a real
junction stays coated in dragged-out material well past the edge.

To see what a stage looks like without driving it:

```bash
uv run python scripts/stage_report.py                      # all shipped stages
uv run python scripts/stage_report.py config/stages/snow.yaml
uv run python scripts/stage_report.py --seeds 20           # sweep seeds instead
```

It prints the width profile, corner mix, surface joins and how close the road
comes to crossing itself.

### Configuration

Four directories, each answering a different question:

| | question | selected with |
| --- | --- | --- |
| `config/cars/` | what are you driving? | `--car` |
| `config/sim/` | how is it simulated? | `--sim` |
| `config/stages/` | what road, how long, how wet? | `--stage` |
| `config/surfaces/` | how do tarmac, gravel, snow and ice behave? | named by a stage |

They are deliberately independent: the same stage under any vehicle model, the
same model on any stage.

Surfaces respond to water individually rather than through one global factor —
a stage's `wetness` makes tarmac slippery from the first drop, while gravel
packs and briefly grips *better* before it floods.

Each surface also carries a colour, so the road is drawn as what it is made
of: grey tarmac, brown gravel, white snow, blue-grey ice, all darkening as
they get wetter. A car file carries a `livery` the same way, which is why the
shipped Delta S4 is in Martini colours. Both are drawing only — no model reads
them — and both are optional, so a file written before they existed still
loads.

The car shows what it is doing as well as where it is: the body warms and its
outline glows as it slides, the front wheels are drawn at the angle they are
actually turned to, and the lights follow the pedals.

**Keyboard**

| Key | Action |
| --- | --- |
| `↑` / `W` | Throttle |
| `↓` / `S` | Brake |
| `←` / `A` | Steer left |
| `→` / `D` | Steer right |
| `Space` | Handbrake |

**Gamepad** — plugged-in controllers are picked up automatically. Defaults are
left stick for steering, right trigger throttle, left trigger brake, and the
bottom face button for handbrake. Axis and button numbering varies between
controllers; check yours with:

```bash
uv run rally gamepad-test
```

### Launch several processes

```bash
uv run rally launch config/launch/sandbox.yaml
```

Starts the processes listed in a YAML launch file.

## Development

```bash
uv run pytest                  # tests
uv run ruff check .            # lint
uv run ruff format .           # format
```

Managing dependencies:

```bash
uv add <package>               # add a runtime dependency
uv add --optional dev <pkg>    # add a dev dependency
uv remove <package>            # remove one
uv sync --extra dev            # rebuild the env from uv.lock
uv lock --upgrade              # re-resolve to newer versions
```

`uv add` / `uv remove` update both `pyproject.toml` and `uv.lock`. Commit
`uv.lock` — it is what makes builds reproducible.

## Layout

```
src/rallysim/
  cli.py          `rally` entry point
  apps/           runnable apps: sandbox, gamepad-test, launch
  core/           config loading, vehicle state
  physics/        vehicle models
  viz/            rendering, camera, input, telemetry overlay
  world/          stage generation, surfaces, stage config
config/cars/      vehicle parameter files
config/sim/       which model, timestep
config/stages/    what road to drive on
config/surfaces/  how each surface grips, looks, wet and dry
config/launch/    launch files
scripts/          probes: handling, stage shape, scripted driving
tests/            pytest suite
```

## Probes

Three scripts for looking at behaviour rather than asserting on it. None is
part of the sim; they exist because some questions are easier answered by
measuring than by reading code.

| | question |
| --- | --- |
| `handling_probe.py` | how does the car behave? grip, slip angles, surfaces |
| `stage_report.py` | what does this stage look like? |
| `drive_probe.py` | can a stage actually be driven, and where does it go wrong? |

`drive_probe.py` drives the real sandbox with scripted input and reports where
and why a run ended. It is a test harness, not a driver — the real one is
still to come.