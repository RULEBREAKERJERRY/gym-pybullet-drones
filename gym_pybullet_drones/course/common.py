"""Shared experiment definitions, CLI conventions and result files."""

import argparse
import csv
import json
import math
from pathlib import Path

SEEDS = (11, 23, 37)
VALIDATION_SEEDS = tuple(range(1000, 1010))
TEST_SEEDS = (2000, 3000, 4000, 5000, 6000)
EPISODES_PER_SEED = 20
TEST = [base + i for base in TEST_SEEDS for i in range(EPISODES_PER_SEED)]
WORKERS, ROLLOUT_STEPS = 4, 512
STEPS, INTERVAL = 262144, 16384
STAGES = ("initial", "best", "final")
PATHS = ("circle", "eight")
WIND_N, MASS_SPAN = 0.012, 0.10
DOMAINS = ("clean", "wind", "mass", "joint")


def domain_name(wind_n, mass_fraction):
    if wind_n:
        return "joint" if mass_fraction else "wind"
    return "mass" if mass_fraction else "clean"


def training_options(parser, *, task=None):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float)
    parser.add_argument("--log-std-init", type=float, help="initial log standard deviation of actions")
    parser.add_argument("--velocity-scale", type=float, help="velocity cost multiplier")
    parser.add_argument("--attitude-scale", type=float, help="angle and angular rate cost multiplier")
    if task in (None, "tracking"):
        parser.add_argument("--tracking-profile", choices=("original", "optimized"),
                            help="BC transfer settings for tracking (default: optimized)")
    if task in (None, "challenge"):
        parser.add_argument("--integral-obs", action="store_true", help="append three position integrals to PPO observations")
        parser.add_argument("--wind-n", type=float, help="maximum base wind force in N (0 disables)")
        parser.add_argument("--mass-fraction", type=float, help="relative mass deviation (0 disables)")
    parser.add_argument("--source", type=Path, required=task == "challenge",
                        help="per-seed hover checkpoints (best for challenge, initial BC otherwise)")
    if task in ("tracking", "challenge"):
        parser.set_defaults(action_layout="motor")
    else:
        parser.add_argument("--action-layout", choices=("motor", "mixed", "attitude"), default="motor")
    if task in (None, "hover"):
        parser.add_argument("--bc", action="store_true", help="train a hover policy from PID demonstrations")
    else:
        parser.set_defaults(bc=False)


def validate_training(parser, args):
    rollout = WORKERS * ROLLOUT_STEPS
    for value in (args.steps, args.eval_every):
        if value is not None and (value <= 0 or value % rollout):
            parser.error(f"--steps and --eval-every must be positive multiples of {rollout}")
    challenge = args.task == "challenge"
    if getattr(args, "integral_obs", False) and not challenge:
        parser.error("--integral-obs requires --task challenge")
    if challenge:
        if not args.source or args.bc:
            parser.error("challenge requires --source with trained hover checkpoints")
        if args.wind_n is None:
            args.wind_n = WIND_N
        if args.mass_fraction is None:
            args.mass_fraction = MASS_SPAN
        if not 0 <= args.wind_n < math.inf or not 0 <= args.mass_fraction < 1:
            parser.error("--wind-n must be finite and nonnegative, --mass-fraction must be in [0, 1)")
    elif getattr(args, "wind_n", None) is not None or getattr(args, "mass_fraction", None) is not None:
        parser.error("wind and mass options require --task challenge")
    if args.task == "tracking" and args.source:
        args.tracking_profile = args.tracking_profile or "optimized"
        if args.log_std_init is None:
            args.log_std_init = -4.6 if args.tracking_profile == "optimized" else -3.5
    elif getattr(args, "tracking_profile", None):
        parser.error("--tracking-profile requires --task tracking and --source")
    tracking_from_scratch = args.task == "tracking" and args.source is None
    if args.velocity_scale is None:
        args.velocity_scale = 1.0
    if args.attitude_scale is None:
        args.attitude_scale = 1.0
    if args.bc:
        if args.task != "hover" or args.source or args.action_layout != "motor":
            parser.error("--bc requires hover with motor actions and no --source")
        if args.steps is not None or args.eval_every is not None or args.learning_rate is not None:
            parser.error("--bc skips PPO, omit PPO options")
    elif args.source and args.action_layout != "motor":
        parser.error("BC checkpoints require --action-layout motor")
    if args.task != "hover" and args.action_layout != "motor":
        parser.error("--action-layout is only available for hover")
    if not args.bc:
        if args.steps is None:
            if tracking_from_scratch:
                args.steps = 1048576
            else:
                args.steps = STEPS if args.source else 524288
        args.eval_every = args.eval_every or (INTERVAL if args.source else 32768)
    if not all(math.isfinite(x) and x >= 0 for x in (args.velocity_scale, args.attitude_scale)):
        parser.error("reward scales must be finite and nonnegative")
    if args.log_std_init is not None and not math.isfinite(args.log_std_init):
        parser.error("--log-std-init must be finite")
    if args.learning_rate is not None and not 0 < args.learning_rate < math.inf:
        parser.error("--lr must be finite and positive")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def result_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, required=True)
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


def evaluate_cli(parser, load_and_eval, *, args=None):
    """Run a task's evaluator on a policy or a selection of validated checkpoints."""
    import torch
    from stable_baselines3 import PPO

    if args is None:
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
    primary = "initial" if config["steps"] == 0 else "best"
    if primary == "initial" and args.stage and set(args.stage) != {"initial"}:
        parser.error("a BC run has only the initial checkpoint")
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
        output /= f"test_{stage}"
        scores = load_and_eval(model, output)
        print(stage, expected, scores)


def validation_steps(steps, interval):
    return [*range(0, steps, interval), steps]


def tracking_groups(root):
    config = json.loads((root / f"seed_{SEEDS[0]}" / "config.json").read_text())
    if config.get("source_model"):
        return ("PID", "BC_raw", "BC", "ppo")
    return ("PID", "ppo")


def tracking_test(root, name, seed):
    if name == "PID":
        return root / "PID"
    folder = f"seed_{seed}"
    if name == "BC_raw":
        return root / name / folder
    return root / folder / ("test_initial" if name == "BC" else "test_best")
