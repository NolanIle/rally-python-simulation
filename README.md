# rallysim

A rally driving simulation sandbox. Vehicle physics in Python, real-time
visualisation with pygame-ce.

Status: early. The car is simulated with tyre slip angles and per-wheel load,
so it slides, drifts and leans on its outside tyres; stages, pace notes and the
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

Drive on a flat test road. Optionally pick a car, a simulation config, or both:

```bash
uv run rally sandbox --car config/cars/lancia_delta_s4.yaml
uv run rally sandbox --sim config/sim/kinematic.yaml    # compare the models
```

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
  world/          test track
config/cars/      vehicle parameter files
config/launch/    launch files
tests/            pytest suite
```