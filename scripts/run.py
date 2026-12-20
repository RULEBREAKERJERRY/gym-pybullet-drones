"""Run one complete course experiment from the repository root."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from gym_pybullet_drones.course.common import SEEDS, tracking_groups, training_options, validate_training

BASIC = "gym_pybullet_drones.course.basic"
ADVANCED = "gym_pybullet_drones.course.advanced"
CHALLENGE = "gym_pybullet_drones.course.challenge"
PACKAGES = {"hover": BASIC, "tracking": ADVANCED, "challenge": CHALLENGE}
SOURCE_DIRS = {"hover": "baseline", "tracking": "sources", "challenge": "source"}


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


def source_files(source, *, challenge=False):
    names = ("config.json", "best_model.zip", "best_validation.json") if challenge else (
        "config.json", "initial_model.zip"
    )
    return [source / f"seed_{seed}" / name for seed in SEEDS for name in names]


def check_sources(source, *, challenge=False):
    for path in source_files(source, challenge=challenge):
        if not path.is_file():
            raise SystemExit(f"Missing source checkpoint file: {path}")


def copy_sources(source, dest, *, challenge=False):
    for path in source_files(source, challenge=challenge):
        folder = dest / path.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, folder)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=PACKAGES)
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--jobs", type=int, default=3, help="maximum simultaneous workers")
    training_options(parser)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.stage == "evaluate":
        allowed = {"task", "stage", "jobs", "output"}
        if any(value != parser.get_default(key) for key, value in vars(args).items() if key not in allowed):
            parser.error("evaluation uses the saved experiment, omit training options")
        manifest = args.output / "experiment.json"
        if not manifest.is_file():
            parser.error("provide the batch training directory containing experiment.json")
        saved = json.loads(manifest.read_text())
        if args.task != saved["task"]:
            parser.error("task disagrees with experiment.json")
        args.bc = saved["bc"]
        return args
    validate_training(parser, args)
    return args


def training_flags(args):
    options = ["--action-layout", args.action_layout] if args.task == "hover" else []
    if args.tracking_profile:
        options.extend(["--tracking-profile", args.tracking_profile])
    if args.bc:
        options.append("--bc")
    for flag, value in (("--lr", args.learning_rate), ("--steps", args.steps),
                        ("--eval-every", args.eval_every), ("--log-std-init", args.log_std_init),
                        ("--velocity-scale", args.velocity_scale), ("--attitude-scale", args.attitude_scale)):
        if value is not None:
            options.extend([flag, value])
    if args.task == "challenge":
        if args.integral_obs:
            options.append("--integral-obs")
        options.extend(["--wind-n", args.wind_n, "--mass-fraction", args.mass_fraction])
    return options


def train_batch(args, package, pool):
    root = args.output
    options = training_flags(args)
    if args.source:
        check_sources(args.source, challenge=args.task == "challenge")
    if root.exists():
        raise SystemExit(f"Choose a new training directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    sources = root / SOURCE_DIRS[args.task]
    if args.source:
        copy_sources(args.source, sources, challenge=args.task == "challenge")

        options.extend(["--source", sources])

    def train_one(seed):
        launch(package + ".train", "--output", root, "--seed", seed, *options,
               log=root / f"seed_{seed}.log")

    list(pool.map(train_one, SEEDS))
    metadata = dict(task=args.task, bc=args.bc)
    (root / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")


def evaluate_batch(args, package, pool):
    root = args.output

    transfer = args.task == "tracking" and "BC" in tracking_groups(root)

    def evaluate_one(seed):
        run_dir = root / f"seed_{seed}"
        stages = ["initial"] if args.bc else ["best"]
        if transfer:
            stages.insert(0, "initial")
            launch(package + ".evaluate", "--policy", root / "sources" / run_dir.name / "initial_model.zip",
                   "--raw-attitude", "--output", root / "BC_raw" / run_dir.name, log=run_dir / "raw.log")
        launch(package + ".evaluate", "--run", run_dir, "--stage", *stages, log=run_dir / "test.log")

    if args.bc or args.task == "tracking":
        list(pool.map(evaluate_one, SEEDS))
        if args.bc:
            return
        launch(package + ".evaluate", "--policy", "pid", "--output", root / "PID", log=root / "PID.log")
    elif args.task == "challenge":
        launch(package + ".evaluate", "--batch", "--output", root, "--jobs", args.jobs,
               log=root / "evaluation.log")
    launch(package + ".compare", "--output", root)
    launch("scripts." + package.split(".")[-1] + ".plot", "--output", root)


def run_experiment(args):
    package = PACKAGES[args.task]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.stage != "evaluate":
            train_batch(args, package, pool)
        if args.stage == "evaluate" or (args.stage == "all" and not args.bc):
            evaluate_batch(args, package, pool)


def main():
    args = parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    run_experiment(args)


if __name__ == "__main__":
    main()
