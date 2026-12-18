"""Audit BC transfers and paired budgets, evaluate selected models and plot the study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from gym_pybullet_drones.course.basic.compare import read_json, test_scores, weights
from gym_pybullet_drones.course.basic.evaluate import load_and_eval, rank
from gym_pybullet_drones.course.common import (
    INTERVAL, REWARDS, SEEDS, STEPS, VALIDATION_SEEDS, read_rows, validation_steps, write_rows,
)
from scripts.basic.study import LOG_STD, RATES, select

STAGES = ("half_best", "half_final", "best", "final")
METRICS = ("xyz_cm", "z_cm", "success_pct", "return")


def audit_run(root, folder, rate, std, group, seed, steps):
    source = root / "baseline" / f"seed_{seed}" / "initial_model.zip"
    cfg = read_json(folder / "config.json")
    expected = dict(seed=seed, steps=steps, reward_group=group, learning_rate=float(rate),
                    eval_every=INTERVAL, validation_seeds=list(VALIDATION_SEEDS),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    if any(cfg[key] != v for key, v in expected.items()) or cfg["policy_kwargs"]["log_std_init"] != std:
        raise ValueError(f"Invalid training config in {folder}")
    if read_json(folder/"runtime.json")["completed_steps"] != steps:
        raise ValueError(f"Missing steps in {folder}")
    original = weights(source)
    original["log_std"].fill_(std)
    restored = weights(folder/"initial_model.zip")
    if restored.keys() != original.keys() or any(not torch.equal(v, restored[k]) for k,v in original.items()):
        raise ValueError(f"BC weights or exploration mismatch in {folder}")
    updates = read_rows(folder/"updates.csv")
    if ([int(r["steps"]) for r in updates] != list(range(2048, steps+1, 2048))
            or any(float(r["optimizer_lr"]) != float(rate) for r in updates)):
        raise ValueError(f"Missing updates or incorrect LR in {folder}")
    val = read_rows(folder/"validation.csv")
    if [int(r["steps"]) for r in val] != validation_steps(steps, INTERVAL):
        raise ValueError(f"Missing validation in {folder}")
    for budget in sorted({STEPS, steps}):
        prefix = "half_" if budget < steps else ""
        best = min((r for r in val if 0 < int(r["steps"]) <= budget), key=rank)
        if int(best["steps"]) != read_json(folder/f"{prefix}best_validation.json")["steps"]:
            raise ValueError(f"Incorrect best checkpoint in {folder}")
        for stage, tick in [("best", int(best["steps"])), ("final", budget)]:
            with ZipFile(folder/f"{prefix}{stage}_model.zip") as z:
                if json.loads(z.read("data"))["num_timesteps"] != tick:
                    raise ValueError(f"Unexpected {prefix}{stage} timestep in {folder}")
    return val


def audit(root, winner):
    history, grid = [], []
    for rate, std, seed in product(RATES, LOG_STD, SEEDS):
        run = root/f"grid/std_{std}"/rate/f"seed_{seed}"
        val = audit_run(root, run, rate, std, "D", seed, STEPS)
        top = min(val[1:], key=rank)
        grid.append(dict(rate=rate, log_std=std, seed=seed, step=top["steps"],
                         val_success_pct=100*float(top["success_rate"]),
                         val_xyz_cm=100*float(top["steady_xyz_mae_m"]),
                         val_final_cm=100*float(val[-1]["steady_xyz_mae_m"])))
        history.extend(dict(phase="grid", group="D", rate=rate, log_std=std, seed=seed, **r) for r in val)
    rate, std = winner["rate"], winner["log_std"]
    for group, seed in product(REWARDS, SEEDS):
        run = root/"rewards"/group/rate/f"seed_{seed}"
        val = audit_run(root, run, rate, std, group, seed, 2*STEPS)
        if group == "D":
            grid_run = root/f"grid/std_{std}"/rate/f"seed_{seed}"
            if val[:1+STEPS//INTERVAL] != read_rows(grid_run/"validation.csv"):
                raise ValueError("D validation differs between short run and long prefix")
            for stage in ("best", "final"):
                a = weights(grid_run/f"{stage}_model.zip")
                b = weights(run/f"half_{stage}_model.zip")
                if any(not torch.equal(v, b[k]) for k,v in a.items()):
                    raise ValueError("D weights differ between short run and long prefix")
        history.extend(dict(phase="rewards", group=group, rate=rate, log_std=std, seed=seed, **r)
                       for r in val)
    write_rows(root/"grid_by_seed.csv", grid)
    write_rows(root/"validation.csv", history)
    return history


def evaluate_snapshot(pair):
    folder, stage = pair
    torch.set_num_threads(1)
    # The same full hover reward is used for reporting every policy's test return.
    load_and_eval(folder/f"{stage}_model.zip", folder/f"test_{stage}")


def summarize(root, rate):
    rows, summary, effects = [], [], []
    for group in ("BC", *REWARDS):
        for stage in (("initial",) if group == "BC" else STAGES):
            budget = 0 if group == "BC" else STEPS if stage.startswith("half") else 2*STEPS
            kind = stage.removeprefix("half_")
            block = []
            for seed in SEEDS:
                run = (root/"baseline" if group == "BC" else root/"rewards"/group/rate)/f"seed_{seed}"
                scores = test_scores(run, stage)
                step = read_json(run/f"{stage}_validation.json")["steps"] if kind == "best" else budget
                block.append(dict(group=group, budget=budget, stage=kind, seed=seed, step=step,
                                  **{k: scores[f"{stage}_{k}"] for k in METRICS}))
            rows.extend(block)
            item = dict(group=group, budget=budget, stage=kind)
            for key in METRICS:
                x = np.array([r[key] for r in block])
                item[key], item[key+"_sd"] = x.mean(), x.std(ddof=1)
            summary.append(item)
    for budget, stage in product([STEPS, 2*STEPS], ["best", "final"]):
        subset = [r for r in rows if r["budget"] == budget and r["stage"] == stage]
        a,b,c,d = np.array([r["xyz_cm"] for r in subset]).reshape(4, len(SEEDS))
        for name, x in [("velocity", (b-a+d-c)/2), ("attitude", (c-a+d-b)/2),
                        ("interaction", d-c-b+a), ("A_minus_D", a-d)]:
            effects.append(dict(budget=budget, stage=stage, contrast=name, delta_cm=x.mean(),
                                sd_cm=x.std(ddof=1), **{f"seed_{s}": v for s,v in zip(SEEDS,x)}))
    write_rows(root/"by_seed.csv", rows)
    write_rows(root/"summary.csv", summary)
    write_rows(root/"effects.csv", effects)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    root = args.output
    winner = select(root)
    history = audit(root, winner)
    if args.evaluate:
        tasks = [(root/"baseline"/f"seed_{s}", "initial") for s in SEEDS]
        tasks += [(root/"rewards"/g/winner["rate"]/f"seed_{s}", stage)
                  for g,s,stage in product(REWARDS, SEEDS, STAGES)]
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(evaluate_snapshot, tasks))
    _, summary = summarize(root, winner["rate"])
    from scripts.basic.study_plot import plot
    plot(root, summary, history)


if __name__ == "__main__":
    main()
