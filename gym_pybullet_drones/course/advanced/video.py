"""Replay PID, PPO and BC + PPO on two matching starts per tracking path."""

import json
from contextlib import closing

from stable_baselines3 import PPO

from ..common import PATHS, tracking_test
from ..recording import Clip, comparison_args, render_movie, select_ppo, tr
from .env import CourseTracking, TrackingPID
from .evaluate import rank


def best_ppo(root, seed):
    """Prefer fewer validation failures, then smaller integrated tracking error."""
    return select_ppo(root, seed, "advanced", rank)


def render(args):
    root = args.output
    ppo = args.ppo or best_ppo(root.parent, args.seed)
    print(f"PPO: {ppo}/seed_{args.seed}/best_model.zip", flush=True)
    with closing(CourseTracking()) as env:
        methods = [("PID", TrackingPID(env), tracking_test(root, "PID", args.seed))]
        for directory, label in ((ppo, "PPO"), (root, "BC + PPO")):
            run = directory / f"seed_{args.seed}"
            config = json.loads((run / "config.json").read_text())
            if bool(config.get("source_model")) != (label == "BC + PPO"):
                raise ValueError("Use --output for the BC + PPO experiment and --ppo for pure PPO.")
            model = PPO.load(run / "best_model.zip", device="cpu")
            if config.get("source_model") and model.num_timesteps == 0:
                label = tr("迁移 BC（第 0 步）", "BC (step 0)")
            methods.append((label, model, tracking_test(directory, "ppo", args.seed)))
        clips = [
            Clip(env, policy, label, episode, path=path,
                 scores=test / "episodes.csv", trace=test / "trajectories.npz")
            for path in PATHS for episode in args.episodes for label, policy, test in methods
        ]
        render_movie(args, "tracking", tr("轨迹跟踪", "Tracking"), clips)


if __name__ == "__main__":
    render(comparison_args(__doc__))
