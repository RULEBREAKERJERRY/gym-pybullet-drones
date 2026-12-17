"""Shared experiment definitions, CLI conventions and result files."""

import argparse
import csv
import json
from pathlib import Path

SEEDS = (11, 23, 37)
VALIDATION_SEEDS = tuple(range(1000, 1010))
TEST_SEEDS = (2000, 3000, 4000, 5000, 6000)
EPISODES_PER_SEED = 20
TEST = [base + i for base in TEST_SEEDS for i in range(EPISODES_PER_SEED)]
STEPS, INTERVAL = 131072, 16384
STAGES = ("initial", "best", "final")
BC_GROUPS = {"A": (False, -1.5), "B": (False, -3.5), "C": (True, -1.5), "D": (True, -3.5)}
RATES = ("3e-4", "1e-4", "3e-5", "1e-5")
PATHS = ("circle", "eight")
REWARDS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}
TRACKING_GROUPS = ("PID", "BC_raw", "BC", *REWARDS)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def result_parser(description, *, advanced=False, default=None):
    parser = argparse.ArgumentParser(description=description)
    choices = ("tracking",) if advanced else ("hover", "bc", "lr")
    parser.add_argument("--experiment", choices=choices, default=choices[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=default,
        required=default is None,
        help="experiment root directory",
    )
    return parser


def evaluation_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--policy", help="pid or a trusted PPO checkpoint path")
    parser.add_argument("--output", "--output-dir", type=Path, help="evaluation destination")
    parser.add_argument("--run", type=Path, help="trained seed directory containing checkpoints")
    parser.add_argument(
        "--stage",
        "--stages",
        choices=STAGES,
        nargs="+",
        help="one or more checkpoints in --run (default: best, initial for BC only)",
    )
    return parser


def evaluate_cli(parser, load_and_eval, *, tracking=False):
    """Run a task's evaluator on a policy or a selection of validated checkpoints."""
    import torch
    from stable_baselines3 import PPO

    args = parser.parse_args()
    policies = [x for x in (args.policy, getattr(args, "checkpoint", None)) if x is not None]
    if len(policies) + int(args.run is not None) != 1:
        parser.error("specify either --policy or --run")
    if args.stage and not args.run:
        parser.error("--stage requires --run")
    raw = getattr(args, "raw_attitude", False)
    if raw and (args.run or policies[0] == "pid"):
        parser.error("--raw-attitude requires a hover checkpoint via --policy")
    torch.set_num_threads(1)
    if not args.run:
        options = {"raw_attitude": True} if raw else {}
        print(json.dumps(load_and_eval(policies[0], args.output, **options), indent=2))
        return

    config = json.loads((args.run / "config.json").read_text())
    primary = "initial" if tracking and config.get("group") == "BC" else "best"
    for stage in args.stage or [primary]:
        model = PPO.load(args.run / f"{stage}_model.zip", device="cpu")
        expected = 0
        if stage == "best":
            expected = json.loads((args.run / "best_validation.json").read_text())["steps"]
        elif stage == "final":
            expected = config["steps"]
        if model.num_timesteps != expected:
            raise ValueError(f"Unexpected {stage} checkpoint step in {args.run}")
        output = args.output or args.run
        # Historical tracking runs keep their primary test files beside the model.
        if not tracking or stage != primary:
            output /= f"test_{stage}"
        scores = load_and_eval(model, output)
        print(stage, expected, scores)


def validation_steps(steps, interval):
    return [*range(0, steps, interval), steps]
