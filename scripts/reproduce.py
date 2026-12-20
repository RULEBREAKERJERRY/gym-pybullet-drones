"""Run the course experiments in dependency order from the repository root."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


def plan(root, jobs, quick=False):
    workers = ["--jobs", str(jobs)]

    def run(task, output, *options, stage="all"):
        return ["scripts.run", "--task", task, "--stage", stage, "--output", root / output,
                *workers, *options]

    baseline = ["--velocity-scale", "0", "--attitude-scale", "1"]
    if quick:
        yield run("hover", "basic_ppo", *baseline, "--steps", "2048", "--eval-every", "2048")
        return

    yield run("hover", "bc", "--bc", stage="train")
    yield run("hover", "bc", stage="evaluate")
    yield run("hover", "basic_ppo", *baseline)
    position = ["--velocity-scale", "0", "--attitude-scale", "0"]
    transfer = ["--source", root / "bc", *position]
    yield run("hover", "basic_bc_ppo", *transfer)

    for name, velocity, attitude in [("position", 0, 0), ("velocity", 1, 0),
                                     ("attitude", 0, 1), ("full", 1, 1)]:
        yield run("tracking", f"tracking_ablation/{name}", "--velocity-scale", velocity,
                  "--attitude-scale", attitude)
    yield ["scripts.ablation", "--task", "tracking", "--output", root / "tracking_ablation"]

    for profile in ("original", "optimized"):
        yield run("tracking", f"tracking_ppo/{profile}", *transfer, "--tracking-profile", profile)
    yield ["scripts.ablation", "--task", "tracking_ppo", "--output", root / "tracking_ppo"]

    base = root / "challenge_ablation"
    source = ["--source", root / "basic_bc_ppo", *position]
    for name, wind, mass in [("clean", 0, 0), ("wind", 0.012, 0),
                             ("mass", 0, 0.10), ("joint", 0.012, 0.10)]:
        yield run("challenge", f"challenge_ablation/{name}", *source,
                  "--wind-n", wind, "--mass-fraction", mass)
    yield ["scripts.ablation", "--task", "challenge", "--output", base]
    yield run("challenge", "challenge_history", *source, "--integral-obs")
    yield ["scripts.challenge_check", "--output", base / "joint", *workers]
    for variant in ("clean", "joint"):
        yield ["scripts.challenge_integral", "--output", base / variant, *workers]
    yield ["scripts.challenge_history", "--output", root / "challenge_history",
           "--baseline", base / "joint"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="test the hover pipeline at 2048 steps per seed")
    parser.add_argument("--dry-run", action="store_true", help="print commands without writing files")
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = args.output or Path("results/quick" if args.quick else "results/reproduce")
    if not args.dry_run:
        if root.exists():
            parser.error(f"{root} already exists. Choose a new directory with --output.")
        root.mkdir(parents=True)
    os.environ.update(MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for step in plan(root, args.jobs, args.quick):
        command = [sys.executable, "-m", *map(str, step)]
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
