"""Run one complete course experiment from the repository root."""

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gym_pybullet_drones.course.common import (
    BC_GROUPS,
    RATES,
    SEEDS,
    STAGES,
    TRACKING_GROUPS,
)

BASIC = "gym_pybullet_drones.course.basic"
ADVANCED = "gym_pybullet_drones.course.advanced"


def launch(module, *args, log=None):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print(" ".join(cmd), flush=True)
    if log is None:
        subprocess.run(cmd, check=True)
    else:
        with log.open("w") as stream:
            result = subprocess.run(cmd, check=False, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"Failed: {module}. See {log}")


def copy_sources(source, dest):
    for seed in SEEDS:
        folder = dest / f"seed_{seed}"
        folder.mkdir(parents=True)
        for name in ("config.json", "initial_model.zip"):
            shutil.copy2(source / folder.name / name, folder)


def hover_run(out, experiment, group, seed):
    folder = out / group / f"seed_{seed}"
    options = (
        ["--group", group]
        if experiment == "bc"
        else ["--learning-rate", group, "--source", out / "baseline"]
    )
    if not all((folder / name).is_file() for name in ("runtime.json", "final_model.zip")):
        if folder.exists():
            raise SystemExit(f"Incomplete training in {folder}. Use another output directory.")
        launch(
            f"{BASIC}.train",
            "--experiment",
            experiment,
            "--output",
            out,
            "--seed",
            seed,
            *options,
            log=out / f"{group}_{seed}.log",
        )
    stages = STAGES if experiment == "bc" else ("best", "final")
    if not all((folder / f"test_{stage}/summary.json").is_file() for stage in stages):
        launch(f"{BASIC}.evaluate", "--run", folder, "--stage", *stages, log=folder / "test.log")


def tracking_run(out, group, seed):
    folder = out / group / f"seed_{seed}"
    if group == "BC_raw":
        source = out / "sources" / folder.name / "initial_model.zip"
        launch(
            f"{ADVANCED}.evaluate",
            "--policy",
            source,
            "--raw-attitude",
            "--output",
            folder,
            log=out / f"{group}_{seed}.log",
        )
        return
    launch(
        f"{ADVANCED}.train",
        "--group",
        group,
        "--seed",
        seed,
        "--output",
        out,
        log=out / f"{group}_{seed}.log",
    )
    stage = "initial" if group == "BC" else "best"
    launch(f"{ADVANCED}.evaluate", "--run", folder, "--stage", stage, log=folder / "test.log")


def run_experiment(experiment, out, jobs):
    groups = {"bc": BC_GROUPS, "lr": RATES, "tracking": TRACKING_GROUPS}[experiment]
    task = "advanced" if experiment == "tracking" else "basic"

    def run(pair):
        group, seed = pair
        if task == "advanced":
            tracking_run(out, group, seed)
        else:
            hover_run(out, experiment, group, seed)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, [(g, s) for s in SEEDS for g in groups if g != "PID"]))
    if experiment == "tracking":
        launch(f"{ADVANCED}.evaluate", "--policy", "pid", "--output", out / "PID", log=out / "PID.log")
    elif experiment == "lr":
        for seed in SEEDS:
            folder = out / "baseline" / f"seed_{seed}"
            launch(
                f"{BASIC}.evaluate",
                "--policy",
                folder / "initial_model.zip",
                "--output",
                folder / "test_initial",
                log=folder / "baseline.log",
            )
    options = ["--experiment", experiment, "--output", out]
    launch(f"gym_pybullet_drones.course.{task}.compare", *options)
    launch(f"scripts.{task}.plot", *options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ("bc", "lr", "tracking")
    parser.add_argument("--experiment", choices=choices)
    parser.add_argument("legacy", nargs="?", choices=choices, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True, help="experiment root directory")
    parser.add_argument("--source", type=Path, help="folder containing the three BC seed directories")
    parser.add_argument("--jobs", type=int, default=3, help="maximum simultaneous workers")
    parser.add_argument("--prepare-only", action="store_true", help="only copy BC sources for tracking")
    args = parser.parse_args()
    if bool(args.experiment) == bool(args.legacy):
        parser.error("choose one --experiment")
    args.experiment = args.experiment or args.legacy
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.prepare_only and args.experiment != "tracking":
        parser.error("--prepare-only is for tracking")
    if args.experiment == "bc":
        if args.source:
            parser.error("bc collects its own demonstrations, omit --source")
        args.output.mkdir(parents=True, exist_ok=True)
    else:
        if not args.source or args.output.exists():
            parser.error("provide --source and a new --output directory")
        for seed in SEEDS:
            for filename in ("config.json", "initial_model.zip"):
                file = args.source / f"seed_{seed}" / filename
                if not file.is_file():
                    parser.error(f"missing BC input: {file}")
        dest = "sources" if args.experiment == "tracking" else "baseline"
        copy_sources(args.source, args.output / dest)
        if args.prepare_only:
            return
    os.environ.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg"
    )
    run_experiment(args.experiment, args.output, args.jobs)


if __name__ == "__main__":
    main()
