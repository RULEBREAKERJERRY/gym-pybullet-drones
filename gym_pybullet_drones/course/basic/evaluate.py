"""Evaluate hover PID, a single policy or multiple checkpoints from a run."""

import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from ..common import (
    EPISODES_PER_SEED,
    TEST,
    TEST_SEEDS,
    evaluate_cli,
    evaluation_parser,
    write_rows,
)
from .env import CourseHover, PIDPolicy


def rank(metrics):
    return -float(metrics["success_rate"]), float(metrics["steady_xyz_mae_m"])


def evaluate(policy, env, seeds):
    """Run deterministic actions on a specified set of initial states."""
    horizon = env.CTRL_FREQ * env.EPISODE_LEN_SEC
    tail_steps = 2 * env.CTRL_FREQ
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        if isinstance(policy, PIDPolicy):
            policy.reset()
        errors, returns = [], []
        for _ in range(horizon):
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, failed, timeout, _ = env.step(action)
            errors.append(np.abs(obs[:3]))
            returns.append(reward)
            if failed or timeout:
                break
        # Hold the terminal position for metric accounting after an early failure.
        held_errors = np.pad(errors, ((0, horizon - len(errors)), (0, 0)), mode="edge")
        tail = held_errors[-tail_steps:]
        rows.append(
            {
                "episode_seed": seed,
                "steps": len(errors),
                "failed": int(failed),
                "failure_reason": env.failure_reason() if failed else "",
                "success": int(not failed and np.all(np.linalg.norm(tail, axis=1) <= 0.10)),
                "return": float(sum(returns)),
                "steady_xyz_mae_m": float(tail.mean()),
                "steady_z_mae_m": float(tail[:, 2].mean()),
            }
        )
    return rows


def summarize(rows):
    return {
        "episodes": len(rows),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "failure_rate": float(np.mean([row["failed"] for row in rows])),
        "mean_return": float(np.mean([row["return"] for row in rows])),
        "steady_xyz_mae_m": float(np.mean([row["steady_xyz_mae_m"] for row in rows])),
        "steady_z_mae_m": float(np.mean([row["steady_z_mae_m"] for row in rows])),
    }


def load_and_eval(policy, output_dir=None):
    """Evaluate a trusted PPO ZIP path, a loaded PPO policy, or 'pid' locally."""
    is_pid = isinstance(policy, str) and policy == "pid"
    if not is_pid and isinstance(policy, (str, Path)):
        policy = PPO.load(policy, device="cpu")
    env = CourseHover(action_layout=getattr(policy, "hover_action_layout", "motor"))
    try:
        if is_pid:
            policy = PIDPolicy(env)
        rows = evaluate(policy, env, TEST)
    finally:
        env.close()
    summary = summarize(rows)
    summary["by_seed"] = {
        str(base): summarize(rows[i * EPISODES_PER_SEED : (i + 1) * EPISODES_PER_SEED])
        for i, base in enumerate(TEST_SEEDS)
    }
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        write_rows(output / "episodes.csv", rows)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = evaluation_parser(__doc__)
    parser.add_argument("checkpoint", nargs="?", help="legacy positional alias of --policy")
    evaluate_cli(parser, load_and_eval)


if __name__ == "__main__":
    main()
