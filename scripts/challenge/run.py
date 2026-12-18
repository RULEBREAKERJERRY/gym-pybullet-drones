"""Run the hover domain study from existing reward-A policy checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
import shutil

from gym_pybullet_drones.course.challenge.env import DOMAINS
from gym_pybullet_drones.course.common import SEEDS
from scripts.run import launch

PACKAGE = "gym_pybullet_drones.course.challenge"


def prepare(root, source):
    if root.exists():
        raise ValueError("Use a new output directory")
    for seed in SEEDS:
        folder = root/"source"/f"seed_{seed}"
        folder.mkdir(parents=True)
        for file in ("config.json", "best_model.zip", "best_validation.json"):
            shutil.copy2(source/folder.name/file, folder/file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("results/hover_bc_search/rewards/A/1e-5"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--stage", choices=("train","evaluate","report","all"), default="all")
    args = parser.parse_args()
    root = args.output
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    if args.jobs < 1:
        parser.error("jobs must be positive")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.stage in ("train", "all"):
            prepare(root, args.source)
            jobs = [pool.submit(launch, PACKAGE+".train", "--output", root, "--domain", d,
                                "--seed", s, log=root/f"{d}_{s}.log")
                    for s,d in product(SEEDS, DOMAINS)]
            for job in jobs:
                job.result()
        if args.stage in ("evaluate", "all"):
            launch(PACKAGE+".evaluate", "--output", root, "--jobs", args.jobs, log=root/"evaluation.log")
    if args.stage in ("report", "all"):
        launch(PACKAGE+".compare", "--output", root)
        launch("scripts.challenge.plot", "--output", root)


if __name__ == "__main__":
    main()
