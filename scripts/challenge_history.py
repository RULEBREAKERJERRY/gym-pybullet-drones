"""Compare integral observations against the four existing challenge controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from gym_pybullet_drones.course.challenge.compare import check_pairing, scores
from gym_pybullet_drones.course.challenge.env import SCENARIOS
from gym_pybullet_drones.course.common import SEEDS, read_rows, write_rows


def compare(history, baseline):
    fields = ("source_sha256", "steps", "eval_every", "learning_rate", "velocity_scale",
              "attitude_scale", "wind_n", "mass_fraction", "initial_log_std")
    for seed in SEEDS:
        path = Path(f"seed_{seed}") / "config.json"
        old, new = (json.loads((root / path).read_text()) for root in (baseline, history))
        if old.get("integral_obs") or not new.get("integral_obs") or new["domain"] != "joint":
            raise ValueError("Expected a 12D joint baseline and a 15D joint run")
        for key in fields:
            if old[key] != new[key]:
                raise ValueError(f"Unmatched {key} for seed {seed}")
    methods = {"PID": history / "pid", "Hover PPO": history / "source",
               "DR-PPO": baseline, "DR-PPO + history": history,
               "DR-PPO + fixed integral": baseline / "integral"}
    paired, summary = {}, []
    for scenario in SCENARIOS:
        for method, folder in methods.items():
            group = []
            for seed in ([0] if method == "PID" else SEEDS):
                test = folder / f"seed_{seed}" / "test_best"
                rows = read_rows(test / f"{scenario}.csv")
                with np.load(test / f"{scenario}.npz") as data:
                    check_pairing(rows, data["errors"], data["initial"], scenario, paired)
                group.append(scores(rows))
            row = dict(scenario=scenario, method=method, models=len(group))
            for key in ("xyz_cm", "success_pct", "failure_pct"):
                values = [item[key] for item in group]
                row[key] = np.mean(values)
                row[key+"_sd"] = np.std(values, ddof=1) if len(group) > 1 else None
            summary.append(row)
            if scenario in ("joint", "stress"):
                print(f"{scenario:7} {method:24} {row['xyz_cm']:.4f} cm  {row['success_pct']:.2f}%")
    write_rows(history / "five_methods.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("results/challenge_ablation/joint"))
    args = parser.parse_args()
    compare(args.output, args.baseline)
