"""Train hover PPO from scratch, PID demonstrations or saved hover BC weights."""

import json

import numpy as np
import torch

from ..training import parse_training, train
from .env import CourseHover, PIDPolicy
from .evaluate import evaluate, rank, summarize


def train_bc(model, env, seed, output):
    """Fit the actor mean to successful PID trajectories before PPO updates."""
    rng = np.random.default_rng(seed)
    pid = PIDPolicy(env)
    states, targets = [], []
    episode_seeds = rng.integers(100_000, 2**31, size=64)
    for episode_seed in episode_seeds:
        obs, _ = env.reset(seed=int(episode_seed))
        pid.reset()
        for step in range(env.CTRL_FREQ * env.EPISODE_LEN_SEC):
            action, _ = pid.predict(obs)
            # Keep each transient step and subsample the long settled portion.
            if step < 60 or step % 6 == 0:
                states.append(obs)
                targets.append(action)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    x, y = torch.as_tensor(np.array(states)), torch.as_tensor(np.array(targets))
    actor = model.policy
    optimizer = torch.optim.Adam(
        list(actor.mlp_extractor.policy_net.parameters()) + list(actor.action_net.parameters()),
        lr=0.001,
    )
    history = []
    for _ in range(60):
        error_sum = 0.0
        for batch in np.array_split(
            rng.permutation(len(x)),
            (len(x) + 255) // 256,
        ):
            predicted = actor.action_net(actor.mlp_extractor.forward_actor(x[batch]))
            error = torch.nn.functional.mse_loss(predicted, y[batch])
            optimizer.zero_grad()
            error.backward()
            optimizer.step()
            error_sum += float(error.detach()) * len(batch)
        history.append(error_sum / len(x))
    (output / "warm_start.json").write_text(
        json.dumps(
            {
                "episodes": len(episode_seeds),
                "samples": len(x),
                "epochs": len(history),
                "episode_seeds": episode_seeds.tolist(),
                "actor_mse": history,
            },
            indent=2,
        )
        + "\n"
    )


def initialize(model, source, env, args, output):
    model.hover_action_layout = args.action_layout
    if source is not None:
        model.policy.load_state_dict(source.policy.state_dict())
    elif args.bc:
        train_bc(model, env, args.seed, output)


def measure(policy, env, seeds):
    return summarize(evaluate(policy, env, seeds))


def parse_args(argv=None):
    return parse_training("hover", __doc__, argv)


def main():
    train(*parse_args(), CourseHover, measure, rank, initialize)


if __name__ == "__main__":
    main()
