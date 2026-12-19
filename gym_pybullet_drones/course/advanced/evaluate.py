"""Evaluate tracking PID, raw-attitude BC or a single 15-input tracking policy."""

import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from ..common import PATHS, TEST, evaluate_cli, evaluation_parser, write_rows
from .env import CourseTracking, TrackingPID
from .metrics import mean_after_2s_cm, tracking_success


def rank(metrics):
    return int(metrics["failures"]), float(metrics["iae_ms"])


class RawAttitudeBC:
    def __init__(self, env, checkpoint):
        self.env = env
        self.policy = PPO.load(checkpoint, device="cpu")

    def predict(self, obs, deterministic=True):
        inputs = obs[:12].copy()
        inputs[3:6] = self.env.rpy[0]
        inputs[9:12] = self.env.ang_v[0]
        return self.policy.predict(inputs, deterministic=deterministic)


def evaluate(policy, env, seeds, output=None):
    """Right-endpoint integral over the entire horizon. Hold last position after failure."""
    rows, traces = [], []
    for path in PATHS:
        for seed in seeds:
            obs, _ = env.reset(seed=seed, options={"path": path})
            if isinstance(policy, TrackingPID):
                policy.reset()
            xyz = np.empty((env.horizon + 1, 3))
            xyz[0] = env.pos[0]
            for i in range(1, env.horizon + 1):
                action, _ = policy.predict(obs, deterministic=True)
                obs, _, failed, timeout, _ = env.step(action)
                xyz[i] = env.pos[0]
                if failed or timeout:
                    xyz[i + 1 :] = xyz[i]
                    break
            ref = env.tables[path][(env.start + np.arange(env.horizon + 1)) % env.horizon, :3]
            dist = np.linalg.norm(xyz[1:] - ref[1:], axis=1)
            after_2s_cm = mean_after_2s_cm(dist, env.CTRL_FREQ)
            passed = tracking_success(failed, i, after_2s_cm, horizon=env.horizon)
            rows.append(
                {
                    "path": path,
                    "episode_seed": seed,
                    "phase_index": env.start,
                    "steps": i,
                    "failed": int(failed),
                    "reason": env.failure_reason() or "",
                    "iae_ms": dist.sum() * env.CTRL_TIMESTEP,
                    "mean_cm": 100 * dist.mean(),
                    "after_2s_cm": after_2s_cm,
                    "rms_cm": 100 * np.sqrt(np.mean(dist**2)),
                    "tracking_success": int(passed),
                }
            )
            if output:
                traces.append(np.column_stack((xyz, ref)))
    if output:
        write_rows(output / "episodes.csv", rows)
        np.savez_compressed(output / "trajectories.npz", xyz_ref=np.stack(traces))
    metrics = {"failures": sum(r["failed"] for r in rows)}
    for path in (*PATHS, "both"):
        block = rows if path == "both" else [r for r in rows if r["path"] == path]
        prefix = "" if path == "both" else f"{path}_"
        # Keep the original path keys for IAE in validation logs and checkpoints.
        metrics["iae_ms" if path == "both" else path] = np.mean([r["iae_ms"] for r in block])
        completed = sum(not r["failed"] and r["steps"] == env.horizon for r in block)
        metrics[prefix + "completion_pct"] = 100 * completed / len(block)
        metrics[prefix + "tracking_success_pct"] = 100 * sum(r["tracking_success"] for r in block) / len(block)
    return metrics


def load_and_eval(policy, output_dir=None, *, raw_attitude=False):
    env = CourseTracking()
    try:
        if policy == "pid":
            policy = TrackingPID(env)
        elif raw_attitude:
            policy = RawAttitudeBC(env, policy)
        elif isinstance(policy, (str, Path)):
            policy = PPO.load(policy, device="cpu")
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        scores = evaluate(policy, env, TEST, output_dir)
        if output_dir is not None:
            (output_dir / "test.json").write_text(json.dumps(scores, indent=2) + "\n")
        return scores
    finally:
        env.close()


def main():
    parser = evaluation_parser(__doc__)
    parser.add_argument(
        "--raw-attitude",
        action="store_true",
        help="use a 12-input hover BC checkpoint without turn references",
    )
    evaluate_cli(parser, load_and_eval)


if __name__ == "__main__":
    main()
