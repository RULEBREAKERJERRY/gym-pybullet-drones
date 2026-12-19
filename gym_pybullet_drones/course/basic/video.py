"""Compare PID, PPO and BC + PPO on two matching hover test starts."""

import json
from contextlib import ExitStack, closing

from stable_baselines3 import PPO

from ..recording import Clip, comparison_args, render_movie, select_ppo, tr
from .env import CourseHover, PIDPolicy
from .evaluate import rank


def best_ppo(root, seed):
    """Select by validation success and then XYZ MAE, without inspecting test data."""
    return select_ppo(root, seed, "basic", rank)


def render(args):
    root = args.output
    ppo = args.ppo or best_ppo(root.parent, args.seed)
    print(f"PPO: {ppo}/seed_{args.seed}/best_model.zip", flush=True)
    with ExitStack() as stack:
        baseline = stack.enter_context(closing(CourseHover()))
        methods = [(baseline, PIDPolicy(baseline), "PID", root / "pid/episodes.csv")]
        for directory, label in ((ppo, "PPO"), (root, "BC + PPO")):
            run = directory / f"seed_{args.seed}"
            config = json.loads((run / "config.json").read_text())
            warm = bool(config.get("source_model") or config.get("pid_warm_start"))
            if warm != (label == "BC + PPO"):
                raise ValueError("Use --output for the BC + PPO experiment and --ppo for pure PPO.")
            model = PPO.load(run / "best_model.zip", device="cpu")
            env = stack.enter_context(closing(CourseHover(action_layout=config["action_layout"])))
            scores = run / "evaluation/episodes.csv"
            if not scores.exists() and (run / "test_best/episodes.csv").exists():
                scores = run / "test_best/episodes.csv"
            methods.append((env, model, label, scores))
        clips = [Clip(env, policy, label, episode, scores=scores)
                 for episode in args.episodes for env, policy, label, scores in methods]
        render_movie(args, "hover", tr("单机悬停", "Hover"), clips)


if __name__ == "__main__":
    render(comparison_args(__doc__))
