"""Validate and compare the paired tracking experiments from saved episodes."""

import hashlib
import json
from collections import Counter
from zipfile import ZipFile

import numpy as np

from ..common import (
    PATHS,
    SEEDS,
    TEST,
    read_rows,
    result_parser,
    tracking_groups,
    tracking_test,
    validation_steps,
    write_rows,
)
from .evaluate import rank
from .metrics import TRACKING_HZ, TRACKING_STEPS, mean_after_2s_cm, tracking_success


def timestep(path):
    with ZipFile(path) as z:
        return json.loads(z.read("data"))["num_timesteps"]


def compare_tracking(root):
    results, history, episodes = [], [], []
    keys = [(path, i) for path in PATHS for i in TEST]
    groups = tracking_groups(root)
    settings = None
    for group in groups:
        for seed in [None] if group == "PID" else SEEDS:
            run = tracking_test(root, group, seed)
            step = 0
            if group == "ppo":
                folder = root / f"seed_{seed}"
                cfg = json.loads((folder / "config.json").read_text())
                assert cfg["seed"] == seed
                assert bool(cfg.get("source_model")) == ("BC" in groups)
                if "BC" in groups:
                    source = root / "sources" / folder.name / "initial_model.zip"
                    assert cfg["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
                current = (cfg["learning_rate"], cfg["policy_kwargs"]["log_std_init"], cfg["steps"],
                           cfg["eval_every"], cfg["velocity_scale"], cfg["attitude_scale"],
                           cfg.get("tracking_profile", "original"), cfg.get("include_initial", False),
                           cfg.get("initial_critic_value"))
                if settings is not None and settings != current:
                    raise ValueError(f"Inconsistent training settings in {folder}")
                settings = current
                val = read_rows(folder / "validation.csv")
                assert [int(x["steps"]) for x in val] == validation_steps(cfg["steps"], cfg["eval_every"])
                best = min(val if cfg.get("include_initial") else val[1:], key=rank)
                step = int(best["steps"])
                assert timestep(folder / "best_model.zip") == step
                assert timestep(folder / "final_model.zip") == cfg["steps"]
                history.extend(dict(group=group, seed=seed, **r) for r in val)
            rows = read_rows(run / "episodes.csv")
            assert [(r["path"], int(r["episode_seed"])) for r in rows] == keys
            with np.load(run / "trajectories.npz") as traces:
                data = traces["xyz_ref"]
            assert data.shape == (len(keys), TRACKING_STEPS + 1, 6) and np.isfinite(data).all()
            if group == "PID":
                pid = data
            else:
                np.testing.assert_array_equal(data[:, 0], pid[:, 0])
                np.testing.assert_array_equal(data[:, :, 3:], pid[:, :, 3:])
            err = np.linalg.norm(data[:, 1:, :3] - data[:, 1:, 3:], axis=2)
            iae = err.sum(axis=1) / TRACKING_HZ
            np.testing.assert_allclose(iae, [float(r["iae_ms"]) for r in rows], atol=1e-10)
            after_2s_cm = mean_after_2s_cm(err)
            failed = np.array([int(r["failed"]) for r in rows], dtype=bool)
            steps = np.array([int(r["steps"]) for r in rows])
            completed = ~failed & (steps == TRACKING_STEPS)
            passed = np.array([
                tracking_success(failure, count, distance)
                for failure, count, distance in zip(failed, steps, after_2s_cm)
            ])
            # Older episode files predate the pass flag. Recompute it from the saved flight.
            for row, success in zip(rows, passed):
                if "tracking_success" in row and int(row["tracking_success"]) != success:
                    raise ValueError(f"Tracking result disagrees with saved trajectory in {run}")
                episodes.append({"group": group, "seed": seed, **row, "tracking_success": int(success)})
            for path in (*PATHS, "both"):
                idx = slice(None) if path == "both" else np.array([r["path"] == path for r in rows])
                values = iae[idx]
                ok = completed[idx]
                results.append(
                    {
                        "group": group,
                        "seed": seed,
                        "path": path,
                        "step": step,
                        "iae_ms": values.mean(),
                        "median_ms": np.median(values),
                        "mean_cm": 100 * err[idx].mean(),
                        "completion_pct": 100 * ok.sum() / len(values),
                        "tracking_success_pct": 100 * passed[idx].sum() / len(values),
                        "failures": int(failed[idx].sum()),
                        "completed_iae_ms": values[ok].mean() if ok.any() else np.nan,
                        "completed_after_2s_cm": after_2s_cm[idx][ok].mean() if ok.any() else np.nan,
                    }
                )
    summary = []
    for group in groups:
        for path in (*PATHS, "both"):
            subset = [r for r in results if r["group"] == group and r["path"] == path]
            row = {"group": group, "path": path, "models": len(subset)}
            row["step_zero_models"] = sum(r["step"] == 0 for r in subset) if group != "PID" else None
            for k in list(subset[0])[4:]:
                v = [r[k] for r in subset]
                row[k] = np.mean(v)
                row[k + "_sd"] = np.std(v, ddof=1) if len(v) > 1 else None
            summary.append(row)
    for name, rows in [
        ("by_seed", results),
        ("summary", summary),
        ("episodes", episodes),
        ("validation", history),
    ]:
        write_rows(root / (name + ".csv"), rows)
    if "BC" in groups:
        pairs = []
        group = "ppo"
        base = [r for r in episodes if r["group"] == "BC"]
        runs = [r for r in episodes if r["group"] == group]
        for name in (*PATHS, "both"):
            common = [
                (float(b["iae_ms"]), float(a["iae_ms"]))
                for b, a in zip(base, runs)
                if b["failed"] == a["failed"] == "0" and name in ("both", a["path"])
            ]
            bc, tuned = np.mean(common, axis=0) if common else (np.nan, np.nan)
            pairs.append(
                {
                    "group": group,
                    "path": name,
                    "paired_completed": len(common),
                    "bc_ms": bc,
                    "tuned_ms": tuned,
                    "change_ms": tuned - bc,
                }
            )
        write_rows(root / "paired_completed.csv", pairs)
    print("Failures", Counter((r["group"], r["reason"]) for r in episodes if r["reason"]))


def main():
    parser = result_parser(__doc__)
    args = parser.parse_args()
    compare_tracking(args.output)


if __name__ == "__main__":
    main()
