"""Replay tracking controllers on the same circle and figure-eight test episodes."""

from contextlib import closing

from stable_baselines3 import PPO

from ..common import PATHS, TEST, tracking_groups, tracking_test
from ..recording import Clip, render_movie, tr, video_parser
from .env import CourseTracking, TrackingPID
from .evaluate import RawAttitudeBC


def render(args):
    root = args.output
    transfer = "BC" in tracking_groups(root)
    seed = f"seed_{args.seed}"
    with closing(CourseTracking()) as env:
        models = [("PID", "PID", TrackingPID(env))]
        if transfer:
            models.extend([
                ("BC_raw", tr("悬停 BC · 原始姿态", "BC / raw attitude"),
                 RawAttitudeBC(env, root / "sources" / seed / "initial_model.zip")),
                ("BC", tr("迁移 BC · 参考姿态", "BC / reference attitude"),
                 PPO.load(root / seed / "initial_model.zip", device="cpu")),
            ])
        models.append(("ppo", "BC + PPO" if transfer else "PPO",
                       PPO.load(root / seed / "best_model.zip", device="cpu")))
        episodes = [args.episode_seed]
        if not transfer:
            episodes.append(TEST[(TEST.index(args.episode_seed) + 20) % len(TEST)])
        clips = []
        for path in PATHS:
            for episode in episodes:
                for key, label, policy in models:
                    test = tracking_test(root, key, args.seed)
                    clips.append(Clip(env, policy, label, episode, path=path,
                                      scores=test / "episodes.csv", trace=test / "trajectories.npz"))
        render_movie(args, "tracking", tr("轨迹跟踪", "Tracking"), clips)


if __name__ == "__main__":
    parser = video_parser(__doc__)
    parser.add_argument("--episode-seed", type=int, default=2000)
    args = parser.parse_args()
    if args.episode_seed not in TEST:
        parser.error("--episode-seed must select a test start")
    render(args)
