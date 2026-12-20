"""Describe a generated stage: width, surfaces, joins and corner mix.

Answers "what does this stage actually look like?" without driving it, which
is the question that comes up every time a stage behaves unexpectedly. Driving
tells you something went wrong; this tells you what the road was doing there.

    uv run python scripts/stage_report.py                     # every shipped stage
    uv run python scripts/stage_report.py config/stages/snow.yaml
    uv run python scripts/stage_report.py --seeds 20          # sweep seeds instead
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from rallysim.world.stage import Stage, generate
from rallysim.world.stage_config import load_stage

SURFACES = Path("config/surfaces/default.yaml")


def curvature(centreline: np.ndarray) -> np.ndarray:
    dx, dy = np.gradient(centreline[:, 0]), np.gradient(centreline[:, 1])
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    return np.abs(dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)


def self_clearance(points: np.ndarray, ignore: int = 60) -> float:
    """Closest approach between two non-adjacent parts of the road."""
    worst = np.inf
    for i in range(0, len(points), 4):
        distance = np.hypot(points[:, 0] - points[i, 0], points[:, 1] - points[i, 1])
        far = np.abs(np.arange(len(points)) - i) > ignore
        if far.any():
            worst = min(worst, float(distance[far].min()))
    return worst


def bar(value: float, full: float, width: int = 28) -> str:
    return "#" * max(1, round(value / full * width))


def describe(stage: Stage, label: str) -> None:
    width, centre = stage.width, stage.centreline
    radius = 1.0 / np.maximum(curvature(centre), 1e-12)
    grip = np.array([stage.surfaces[i].grip_scale for i in stage.surface_index])

    print(f"\n{'=' * 72}\n{label}  --  {stage.length:.0f} m, seed {stage.seed}\n{'=' * 72}")

    print(
        f"\n  width      {width.min():.2f} - {width.max():.2f} m "
        f"(mean {width.mean():.2f})"
        f"   narrowest half-width {width.min() / 2:.2f} m"
    )
    print(f"  clearance  {self_clearance(centre):.1f} m to its own road (needs > {width.max():.1f})")
    print(f"  surfaces   {len(stage.surfaces)} objects: {', '.join(s.name for s in stage.surfaces)}")

    # Bands must partition the road, or the shares do not add to 100 and the
    # bars mislead: "straight" is a subset of "open", not a sibling of it.
    straight = curvature(centre) < 1e-4
    print("\n  corner mix")
    for name, mask in (
        ("hairpin   <30 m", radius < 30.0),
        ("tight   30-80 m", (radius >= 30.0) & (radius < 80.0)),
        ("fast   80-200 m", (radius >= 80.0) & (radius < 200.0)),
        ("open     >200 m", (radius >= 200.0) & ~straight),
        ("dead straight", straight),
    ):
        share = 100.0 * mask.mean()
        print(f"    {name:16s} {share:5.1f}%  {bar(share, 100.0)}")

    print("\n  width along the stage")
    step = max(1, len(width) // 12)
    for a in range(0, len(width) - 1, step):
        seg = width[a : a + step]
        print(f"    {a:5d} m  {seg.mean():4.1f} m  {bar(seg.mean(), width.max())}")

    print(f"\n  surface joins ({len(stage.transitions)})")
    for change in stage.transitions:
        print(
            f"    {change.index:5d} m  {change.before:>22s} -> {change.after:<22s}"
            f" over {change.length:4.0f} m"
        )
    worst = float(np.abs(np.diff(grip)).max()) if len(grip) > 1 else 0.0
    print(f"    worst grip step between adjacent metres: {worst:.4f}")

    # The pinches are the part a section's character cannot predict, so they
    # are worth calling out separately: a narrowing on a fast section is the
    # one most likely to catch a driver out.
    narrow = width < width.min() + 0.15 * (width.max() - width.min())
    if narrow.any():
        runs, start = [], None
        for i, flag in enumerate(narrow):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                runs.append((start, i))
                start = None
        if start is not None:
            runs.append((start, len(narrow)))
        print(f"\n  narrowest stretches ({len(runs)})")
        for a, b in runs[:8]:
            median = float(np.median(radius[a:b]))
            shape = "straight" if median > 2000.0 else f"{median:.0f} m radius"
            print(f"    {a:5d} - {b:5d} m   {width[a:b].min():.2f} m   {shape}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*", help="stage files; default is all shipped")
    parser.add_argument("--seed", type=int, help="override the stage's own seed")
    parser.add_argument("--seeds", type=int, help="instead sweep this many seeds of default.yaml")
    args = parser.parse_args()

    if args.seeds:
        settings = load_stage(Path("config/stages/default.yaml"), SURFACES)
        print(f"{'seed':>5} {'width':>13} {'clear':>7} {'joins':>6} {'surf':>5} {'gripstep':>9}")
        for seed in range(args.seeds):
            stage = generate(
                seed,
                length=settings.length,
                width=settings.width,
                surfaces=settings.surfaces,
                elevation_amplitude=settings.elevation_amplitude,
            )
            grip = np.array([stage.surfaces[i].grip_scale for i in stage.surface_index])
            print(
                f"{seed:5d} {stage.width.min():5.2f}-{stage.width.max():5.2f} "
                f"{self_clearance(stage.centreline):7.1f} {len(stage.transitions):6d} "
                f"{len(stage.surfaces):5d} {np.abs(np.diff(grip)).max():9.4f}"
            )
        return 0

    paths = [Path(p) for p in args.stages] or sorted(Path("config/stages").glob("*.yaml"))
    for path in paths:
        settings = load_stage(path, SURFACES)
        stage = generate(
            args.seed if args.seed is not None else settings.seed,
            length=settings.length,
            width=settings.width,
            surfaces=settings.surfaces,
            elevation_amplitude=settings.elevation_amplitude,
        )
        describe(stage, f"{path.name}  (wetness {settings.wetness:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
