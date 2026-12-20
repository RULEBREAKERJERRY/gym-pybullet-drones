"""Compare PID, the original policy and fine-tuning under paired disturbances."""

from contextlib import ExitStack, closing

from stable_baselines3 import PPO

from ..basic.env import PIDPolicy
from ..common import TEST
from ..recording import Clip, render_movie, tr, video_parser
from .env import IntegralHover, RobustHover
from .integral import IntegralPolicy
from .evaluate import policy_folder, training_domain, uses_history


def render(args):
    root = args.output
    integral = getattr(args, "integral", False)
    domain = training_domain(root)
    labels = {
        "clean": tr("无扰动续训", "Clean fine-tuning"),
        "wind": tr("风扰随机化", "Wind randomization"),
        "mass": tr("质量随机化", "Mass randomization"),
        "joint": tr("联合随机化", "Joint randomization"),
    }
    pid_test = policy_folder(root, domain, "pid", 0) / "test_best"
    methods = [(domain, labels[domain])]
    if not integral:
        methods.insert(0, ("source", tr("原悬停策略", "Source policy")))
    models = []
    for method, label in methods:
        folder = policy_folder(root, domain, method, args.seed)
        models.append((PPO.load(folder / "best_model.zip", device="cpu"), label, folder / "test_best"))
    with ExitStack() as stack:
        clips = []
        for name, title in [("wind", tr("仅风扰", "Wind")), ("mass", tr("仅质量变化", "Mass")),
                            ("joint", tr("联合扰动", "Combined")), ("stress", tr("压力测试", "Stress"))]:
            env = stack.enter_context(closing(RobustHover(name)))
            comparisons = [(PIDPolicy(env), "PID", pid_test), *models]
            if integral:
                model, _, _ = models[-1]
                test = root / "integral" / f"seed_{args.seed}" / "test_best"
                comparisons.append((IntegralPolicy(model, env.CTRL_FREQ), "PPO + I", test))
            for model, label, test in comparisons:
                replay_env = env
                if uses_history(model):
                    replay_env = stack.enter_context(closing(IntegralHover(name)))
                    label = tr("积分观测 PPO", "PPO + history")
                clips.append(Clip(replay_env, model, label, args.episode_seed, scenario=title,
                                  scores=test / f"{name}.csv", trace=test / f"{name}.npz"))
        render_movie(args, "challenge_integral" if integral else "challenge", tr("抗扰悬停", "Robust hover"), clips)


if __name__ == "__main__":
    parser = video_parser(__doc__)
    parser.add_argument("--episode-seed", type=int, default=2000)
    parser.add_argument("--integral", action="store_true")
    args = parser.parse_args()
    if args.episode_seed not in TEST:
        parser.error("--episode-seed must select a test start")
    render(args)
