"""Evaluate a single policy or compare challenge runs against PID and their source."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from ..basic.env import PIDPolicy
from ..basic.evaluate import evaluate, summarize
from ..common import MASS_SPAN, SEEDS, TEST, WIND_N, evaluate_cli, evaluation_parser, write_rows
from .env import SCENARIOS, IntegralHover, RobustHover
from .integral import IntegralPolicy


def training_domain(root):
    config = root / f"seed_{SEEDS[0]}" / "config.json"
    return json.loads(config.read_text())["domain"]


def cases(domain):
    for scenario in SCENARIOS:
        for method in ("pid", "source", domain):
            for seed in ([0] if method == "pid" else SEEDS):
                yield method, seed, "best", scenario
    for seed in SEEDS:
        yield domain, seed, "final", "joint"


def policy_folder(root, domain, method, seed):
    return (root if method == domain else root / method) / f"seed_{seed}"


def uses_history(policy):
    return getattr(getattr(policy, "observation_space", None), "shape", None) == (15,)


def load_and_eval(policy, output_dir=None, *, scenario="joint", wind_n=WIND_N, mass_fraction=MASS_SPAN):
    if isinstance(policy, (str, Path)) and policy != "pid":
        policy = PPO.load(policy, device="cpu")
    env_class = IntegralHover if uses_history(policy) else RobustHover
    env = env_class(scenario, wind_n=wind_n, mass_fraction=mass_fraction)
    try:
        if policy == "pid":
            policy = PIDPolicy(env)
        rows = evaluate(policy, env, TEST)
    finally:
        env.close()
    summary = dict(scenario=scenario, wind_n=wind_n, mass_fraction=mass_fraction, **summarize(rows))
    if output_dir is not None:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        write_rows(folder / "episodes.csv", rows)
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


class TraceHover(RobustHover):
    """Collect positions without changing the base hover evaluation or observations."""
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.initial = obs[:12].copy()
        self.positions = [obs[:3].copy()]
        return obs, info

    def step(self, action):
        obs, *rest = super().step(action)
        self.positions.append(obs[:3].copy())
        return (obs, *rest)


class TraceIntegralHover(TraceHover, IntegralHover):
    """Record the same 12 physical coordinates for paired initial-state checks."""


def test_case(args, *, integral_output=None):
    folder, (method, seed, stage, scenario) = args
    torch.set_num_threads(1)
    output = (integral_output or folder)/f"test_{stage}"
    output.mkdir(parents=True, exist_ok=True)
    policy = None if method == "pid" else PPO.load(folder/f"{stage}_model.zip", device="cpu")
    env = TraceIntegralHover(scenario) if uses_history(policy) else TraceHover(scenario)
    try:
        if method == "pid":
            policy = PIDPolicy(env)
        else:
            metadata = "config.json" if stage == "final" else "best_validation.json"
            expected = json.loads((folder / metadata).read_text())["steps"]
            if expected != policy.num_timesteps or seed != policy.seed:
                raise ValueError(folder)
            if integral_output is not None:
                policy = IntegralPolicy(policy, env.CTRL_FREQ)
        rows, traces, initial = [], [], []
        for episode_seed in TEST:
            row, = evaluate(policy, env, [episode_seed])
            path = np.pad(np.asarray(env.positions), ((0, 240-row["steps"]), (0, 0)), mode="edge")
            tail = path[-60:]
            rows.append(dict(method=method, seed=seed, stage=stage, scenario=scenario,
                             **env.conditions, **row, steady_xy_mae_m=float(np.abs(tail[:, :2]).mean()),
                             steady_z_bias_m=float(tail[:, 2].mean()),
                             max_tail_distance_m=float(np.linalg.norm(tail, axis=1).max())))
            traces.append(path)
            initial.append(env.initial)
        np.savez_compressed(output/f"{scenario}.npz", errors=traces, initial=initial)
        write_rows(output/f"{scenario}.csv", rows)
    finally:
        env.close()
    return method, seed, stage, scenario


def main():
    parser = evaluation_parser(__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--wind-n", type=float)
    parser.add_argument("--mass-fraction", type=float)
    parser.add_argument("--batch", action="store_true", help="evaluate all paired test scenarios")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.batch:
        if (not args.output or args.jobs < 1 or args.policy or args.run or args.stage or args.scenario
                or args.wind_n is not None or args.mass_fraction is not None):
            parser.error("--batch takes --output and optional --jobs only")
        root = args.output
        domain = training_domain(root)
        tasks = [(policy_folder(root, domain, case[0], case[1]), case) for case in cases(domain)]
        with ProcessPoolExecutor(args.jobs) as pool:
            for item in pool.map(test_case, tasks):
                print(item, flush=True)
        return
    wind = WIND_N if args.wind_n is None else args.wind_n
    mass = MASS_SPAN if args.mass_fraction is None else args.mass_fraction
    scenario = args.scenario or "joint"
    if not 0 <= wind < np.inf or not 0 <= mass < (0.5 if scenario == "stress" else 1):
        parser.error("invalid wind or mass range for this scenario")
    evaluator = partial(load_and_eval, scenario=scenario, wind_n=wind, mass_fraction=mass)
    evaluate_cli(parser, evaluator, args=args)


if __name__ == "__main__":
    main()
