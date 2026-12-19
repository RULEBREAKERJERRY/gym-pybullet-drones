"""Summarize matched training ablations from completed course experiments."""

import argparse
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from gym_pybullet_drones.course.advanced.metrics import tracking_success
from gym_pybullet_drones.course.common import DOMAINS, PATHS, SEEDS, read_rows, write_rows

TRACKING_WEIGHTS = {
    "position": (0, 0),
    "velocity": (1, 0),
    "attitude": (0, 1),
    "full": (1, 1),
}


def validate_configs(task, configs):
    if task == "tracking":
        factors = ("velocity_scale", "attitude_scale")
        expected = TRACKING_WEIGHTS
        control = "position"
    else:
        factors = ("wind_n", "mass_fraction")
        joint = configs["joint", SEEDS[0]]
        wind, mass = (joint[key] for key in factors)
        if not 0 < wind < math.inf or not 0 < mass < 1:
            raise ValueError("The joint challenge run must use positive wind and mass ranges")
        expected = {"clean": (0, 0), "wind": (wind, 0), "mass": (0, mass), "joint": (wind, mass)}
        control = "clean"

    ignored = {*factors, "source_model", "platform"}
    if task == "challenge":
        ignored.add("domain")

    for (variant, seed), config in configs.items():
        label = f"{variant}/seed_{seed}"
        if config["task"] != task or config["seed"] != seed:
            raise ValueError(f"Unexpected task or seed in {label}/config.json")
        if task == "challenge" and config["domain"] != variant:
            raise ValueError(f"Unexpected training domain in {label}/config.json")
        if tuple(config[key] for key in factors) != expected[variant]:
            raise ValueError(f"Expected {dict(zip(factors, expected[variant]))} in {label}/config.json")

        reference = configs[control, seed]
        different = sorted(
            key for key in (config.keys() | reference.keys()) - ignored
            if key not in config or key not in reference or config[key] != reference[key]
        )
        if different:
            raise ValueError(f"{label} differs from {control}/seed_{seed} in {', '.join(different)}")


def include_tracking_success(output, results):
    """Recover the pass rate for older tracking runs from their per-episode errors."""
    for variant, rows in results.items():
        if not rows or "tracking_success_pct" in rows[0]:
            continue
        source = output / variant / "episodes.csv"
        if not source.is_file():
            warnings.warn(f"Missing {source}. Omitting tracking_success_pct from the ablation.")
            return False
        outcomes = defaultdict(list)
        for episode in read_rows(source):
            if episode["group"] != "ppo":
                continue
            passed = tracking_success(
                bool(int(episode["failed"])), int(episode["steps"]), float(episode["after_2s_cm"])
            )
            for path in (episode["path"], "both"):
                outcomes[path, episode["seed"]].append(passed)
        for row in rows:
            if row["group"] == "ppo":
                key = row["path"], row["seed"]
                if key not in outcomes:
                    raise ValueError(f"Missing test episodes for {key} in {source}")
                row["tracking_success_pct"] = 100 * mean(outcomes[key])
    return True


def summarize_ablation(task, output):
    if task == "tracking":
        variants, case_key, cases = TRACKING_WEIGHTS, "path", (*PATHS, "both")
        method_key, metrics = "group", ("iae_ms", "completion_pct")
    else:
        variants, case_key, cases = DOMAINS, "scenario", (*DOMAINS, "stress")
        method_key, metrics = "method", ("xyz_cm", "success_pct")
    control = next(iter(variants))
    configs = {
        (variant, seed): json.loads((output / variant / f"seed_{seed}" / "config.json").read_text())
        for variant in variants for seed in SEEDS
    }
    validate_configs(task, configs)
    results = {variant: read_rows(output / variant / "by_seed.csv") for variant in variants}
    if task == "tracking" and include_tracking_success(output, results):
        metrics += ("tracking_success_pct",)

    expected_cases = {(case, seed) for case in cases for seed in SEEDS}
    control_scores = {}
    by_seed, summary = [], []
    for variant in variants:
        source = output / variant / "by_seed.csv"
        method = "ppo" if task == "tracking" else variant
        values = {}
        for row in results[variant]:
            if row[method_key] != method or row.get("stage", "best") != "best":
                continue
            key = row[case_key], int(row["seed"])
            if key in values:
                raise ValueError(f"Duplicate test result for {key} in {source}")
            values[key] = {metric: float(row[metric]) for metric in metrics}
        if values.keys() != expected_cases:
            raise ValueError(f"Expected all test scenarios and training seeds in {source}")
        if variant == control:
            control_scores = values

        for case in cases:
            block = []
            for seed in SEEDS:
                row = dict(variant=variant, seed=seed)
                row[case_key] = case
                for metric in metrics:
                    value = values[case, seed][metric]
                    row[metric] = value
                    row[f"{metric}_delta"] = value - control_scores[case, seed][metric]
                block.append(row)
            by_seed.extend(block)
            aggregate = {"variant": variant, case_key: case, "models": len(block)}
            for metric in (*metrics, *(f"{name}_delta" for name in metrics)):
                observations = [row[metric] for row in block]
                aggregate[metric] = mean(observations)
                aggregate[f"{metric}_sd"] = stdev(observations)
            summary.append(aggregate)

    write_rows(output / "ablation_by_seed.csv", by_seed)
    write_rows(output / "ablation_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("tracking", "challenge"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="directory containing the four evaluated runs")
    args = parser.parse_args()
    try:
        summarize_ablation(args.task, args.output)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
