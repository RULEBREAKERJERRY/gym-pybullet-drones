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


def validate_transfer(variant, config):
    """Check each preset, then compare everything except the intended changes."""
    optimized = variant == "optimized"
    if not config.get("source_sha256") or config.get("bc"):
        raise ValueError("Expected tracking transfer with a source_sha256")
    policy = config["policy_kwargs"].copy()
    noise = policy.pop("log_std_init")
    value = config.get("initial_critic_value")
    if (config.get("tracking_profile", "original") != variant
            or config.get("include_initial", False) != optimized
            or noise != (-4.6 if optimized else -3.5)
            or (optimized and (value is None or not math.isclose(value, 1 / (1 - config["gamma"]))))
            or (not optimized and value is not None)):
        raise ValueError(f"Expected the default {variant} tracking profile for seed {config['seed']}")
    return dict(config, policy_kwargs=policy)


def validate_configs(task, configs):
    ignored = {"source_model", "platform"}
    if task == "tracking_ppo":
        configs = {key: validate_transfer(key[0], cfg) for key, cfg in configs.items()}
        control = "original"
        ignored.update(("tracking_profile", "include_initial", "initial_critic_value"))
        task = "tracking"
        factors = None
    elif task == "tracking":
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

    if factors:
        ignored.update(factors)
    if task == "challenge":
        ignored.add("domain")

    for (variant, seed), config in configs.items():
        label = f"{variant}/seed_{seed}"
        if config["task"] != task or config["seed"] != seed:
            raise ValueError(f"Unexpected task or seed in {label}/config.json")
        if task == "challenge" and config["domain"] != variant:
            raise ValueError(f"Unexpected training domain in {label}/config.json")
        if factors and tuple(config[key] for key in factors) != expected[variant]:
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
    transfer = task == "tracking_ppo"
    if task == "tracking" or transfer:
        variants = ("original", "optimized") if transfer else TRACKING_WEIGHTS
        case_key, cases = "path", (*PATHS, "both")
        method_key, metrics = "group", ("iae_ms", "completion_pct")
    else:
        variants, case_key, cases = DOMAINS, "scenario", (*DOMAINS, "stress")
        method_key, metrics = "method", ("xyz_cm", "success_pct")
    configs = {
        (variant, seed): json.loads((output / variant / f"seed_{seed}" / "config.json").read_text())
        for variant in variants for seed in SEEDS
    }
    validate_configs(task, configs)
    results = {variant: read_rows(output / variant / "by_seed.csv") for variant in variants}
    if transfer:
        variants = ("BC", *variants)
        results["BC"] = results["original"]
    control = next(iter(variants))
    if transfer or (task == "tracking" and include_tracking_success(output, results)):
        metrics += ("tracking_success_pct",)

    expected_cases = {(case, seed) for case in cases for seed in SEEDS}
    control_scores = {}
    by_seed, summary = [], []
    for variant in variants:
        source = output / ("original" if variant == "BC" else variant) / "by_seed.csv"
        method = variant if task == "challenge" or variant == "BC" else "ppo"
        values = {}
        for row in results[variant]:
            if row[method_key] != method or row.get("stage", "best") != "best":
                continue
            key = row[case_key], int(row["seed"])
            if key in values:
                raise ValueError(f"Duplicate test result for {key} in {source}")
            values[key] = {metric: float(row[metric]) for metric in metrics}
            if transfer:
                step = int(row["step"])
                if step < 0 or (variant == "BC" and step) or (variant == "original" and not step):
                    raise ValueError(f"Unexpected {variant} step in {source}")
                values[key]["step"] = step
        if values.keys() != expected_cases:
            raise ValueError(f"Expected all test scenarios and training seeds in {source}")
        if variant == control:
            control_scores = values

        for case in cases:
            block = []
            for seed in SEEDS:
                row = dict(variant=variant, seed=seed)
                row[case_key] = case
                if transfer:
                    row["step"] = values[case, seed]["step"]
                for metric in metrics:
                    value = values[case, seed][metric]
                    row[metric] = value
                    row[f"{metric}_delta"] = value - control_scores[case, seed][metric]
                block.append(row)
            by_seed.extend(block)
            aggregate = {"variant": variant, case_key: case, "models": len(block)}
            if transfer:
                aggregate["step_zero_models"] = sum(row["step"] == 0 for row in block)
            for metric in (*metrics, *(f"{name}_delta" for name in metrics)):
                observations = [row[metric] for row in block]
                aggregate[metric] = mean(observations)
                aggregate[f"{metric}_sd"] = stdev(observations)
            summary.append(aggregate)

    write_rows(output / "ablation_by_seed.csv", by_seed)
    write_rows(output / "ablation_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("tracking", "tracking_ppo", "challenge"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="directory containing the evaluated runs")
    args = parser.parse_args()
    try:
        summarize_ablation(args.task, args.output)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
