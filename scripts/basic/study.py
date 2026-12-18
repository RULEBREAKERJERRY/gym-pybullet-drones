"""Paired BC hover study. Select hyperparameters using validation metrics only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean

from gym_pybullet_drones.course.common import INTERVAL, REWARDS, SEEDS, STEPS, read_rows, write_rows
from scripts.run import BASIC, copy_sources, launch

RATES = ("3e-6", "1e-5", "3e-5")
LOG_STD = (-2.5, -3.5, -4.5)


def train(root, directory, rate, std, group, seed, long=False):
    out = root / directory
    out.mkdir(parents=True, exist_ok=True)
    launch(f"{BASIC}.train", "--experiment", "lr", "--source", root/"baseline",
           "--learning-rate", rate, "--log-std-init", std, "--reward-group", group,
           "--seed", seed, "--output", out, "--steps", STEPS*(2 if long else 1),
           "--eval-every", INTERVAL, *(["--save-half"] if long else []),
           log=out/f"{rate}_{seed}.log")


def select(root):
    rows = []
    for rate, std in product(RATES, LOG_STD):
        checkpoints = []
        for seed in SEEDS:
            run = root/f"grid/std_{std}"/rate/f"seed_{seed}"
            val = read_rows(run/"validation.csv")
            if [int(r["steps"]) for r in val] != list(range(0, STEPS+1, INTERVAL)):
                raise ValueError(run)
            best = min(val[1:], key=lambda r: (-float(r["success_rate"]), float(r["steady_xyz_mae_m"])))
            if int(best["steps"]) != json.loads((run/"best_validation.json").read_text())["steps"]:
                raise ValueError(run)
            checkpoints.append(best)
        rows.append(dict(rate=rate, log_std=std,
                         val_success_pct=mean(float(r["success_rate"])*100 for r in checkpoints),
                         val_xyz_cm=mean(float(r["steady_xyz_mae_m"])*100 for r in checkpoints)))
    rows.sort(key=lambda r: (-r["val_success_pct"], r["val_xyz_cm"]))
    write_rows(root/"grid.csv", rows)
    (root/"selection.json").write_text(json.dumps(rows[0], indent=2)+"\n")
    return rows[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/ppo_lr_20261217/baseline"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    if args.output.exists():
        parser.error("choose a new output directory")
    for seed in SEEDS:
        for name in ("config.json", "initial_model.zip"):
            source = args.source / f"seed_{seed}" / name
            if not source.is_file():
                parser.error(f"missing source file: {source}")
    os.environ.setdefault("MPLBACKEND", "Agg")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    root = args.output
    root.mkdir(parents=True)
    copy_sources(args.source, root/"baseline")
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = [pool.submit(train, root, f"grid/std_{std}", rate, std, "D", seed)
                 for std, rate, seed in product(LOG_STD, RATES, SEEDS)]
        for task in tasks:
            task.result()
        winner = select(root)
        rate, std = winner["rate"], winner["log_std"]
        tasks = [pool.submit(train, root, f"rewards/{group}", rate, std, group, seed, True)
                 for seed, group in product(SEEDS, REWARDS)]
        for task in tasks:
            task.result()
    launch("scripts.basic.study_results", "--output", root, "--jobs", args.jobs, "--evaluate")


if __name__ == "__main__":
    main()
