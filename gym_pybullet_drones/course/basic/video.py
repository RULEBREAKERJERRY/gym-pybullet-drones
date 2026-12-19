"""Replay PID and the selected hover policy from four paired initial states."""

import json
from contextlib import closing

from stable_baselines3 import PPO

from ..common import TEST
from ..recording import Clip, render_movie, tr, video_parser
from .env import CourseHover, PIDPolicy


def render(args):
    root = args.output
    run = root / f"seed_{args.seed}"
    config = json.loads((run / "config.json").read_text())
    model = PPO.load(run / "best_model.zip", device="cpu")
    label = "BC + PPO" if config.get("source_model") else "PPO"
    scores = run / "evaluation/episodes.csv"
    if not scores.exists() and (run / "test_best/episodes.csv").exists():
        scores = run / "test_best/episodes.csv"
    with closing(CourseHover()) as baseline, closing(CourseHover(action_layout=config["action_layout"])) as env:
        pid = PIDPolicy(baseline)
        clips = []
        for episode in args.episodes:
            clips.append(Clip(baseline, pid, "PID", episode, scores=root / "pid/episodes.csv"))
            clips.append(Clip(env, model, label, episode, scores=scores))
        render_movie(args, "hover", tr("单机悬停", "Hover"), clips)


if __name__ == "__main__":
    parser = video_parser(__doc__)
    parser.add_argument("--episodes", nargs=4, type=int, default=[2000, 3000, 4000, 5000])
    args = parser.parse_args()
    if not set(args.episodes).issubset(TEST):
        parser.error("--episodes must select four test starts")
    render(args)
