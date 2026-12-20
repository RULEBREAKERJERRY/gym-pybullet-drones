"""Train tracking PPO from scratch or fine-tune a hover BC policy."""

import torch

from ..training import parse_training, train
from .env import CourseTracking
from .evaluate import evaluate, rank


def initialize(model, source, env, args, output):
    """Keep the 12 error channels and start the three new inputs at zero."""
    if source is None:
        return
    state = source.policy.state_dict()
    for name in ("policy_net", "value_net"):
        key = f"mlp_extractor.{name}.0.weight"
        state[key] = torch.nn.functional.pad(state[key], (0, 3))
    model.policy.load_state_dict(state)
    optimized = args.tracking_profile == "optimized"
    initial_value = None
    if optimized:
        # Approximate the discounted return of a stable flight earning one per step.
        initial_value = 1 / (1 - model.gamma)
        with torch.no_grad():
            model.policy.value_net.weight.zero_()
            model.policy.value_net.bias.fill_(initial_value)
    return dict(tracking_profile=args.tracking_profile, include_initial=optimized,
                initial_critic_value=initial_value)


def parse_args(argv=None):
    return parse_training("tracking", __doc__, argv)


def main():
    train(*parse_args(), CourseTracking, evaluate, rank, initialize)


if __name__ == "__main__":
    main()
