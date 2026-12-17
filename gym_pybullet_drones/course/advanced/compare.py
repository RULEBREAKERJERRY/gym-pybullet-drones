"""Validate and compare the paired tracking experiments from saved episodes."""

import hashlib
import json
from collections import Counter
from zipfile import ZipFile

import numpy as np

from ..common import (
    INTERVAL,
    PATHS,
    REWARDS,
    SEEDS,
    STEPS,
    TEST,
    TRACKING_GROUPS,
    read_rows,
    result_parser,
    validation_steps,
    write_rows,
)
from .evaluate import rank


def timestep(path):
    with ZipFile(path) as z:
        return json.loads(z.read("data"))["num_timesteps"]


def compare_tracking(root):
    results, history, episodes = [], [], []
    keys = [(path, i) for path in PATHS for i in TEST]
    for group in TRACKING_GROUPS:
        for seed in [None] if group == "PID" else SEEDS:
            run = root / group if not seed else root / group / f"seed_{seed}"
            step = 0
            if seed and group != "BC_raw":
                source = root / "sources" / f"seed_{seed}" / "initial_model.zip"
                cfg = json.loads((run / "config.json").read_text())
                assert cfg["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
                assert cfg["seed"] == seed and cfg["group"] == group and cfg["learning_rate"] == 1e-5
            if group in REWARDS:
                val = read_rows(run / "validation.csv")
                assert [int(x["steps"]) for x in val] == validation_steps(STEPS, INTERVAL)
                best = min(val[1:], key=rank)
                step = int(best["steps"])
                assert (
                    timestep(run / "best_model.zip") == step
                    and timestep(run / "final_model.zip") == STEPS
                )
                history.extend(dict(group=group, seed=seed, **r) for r in val)
            rows = read_rows(run / "episodes.csv")
            assert [(r["path"], int(r["episode_seed"])) for r in rows] == keys
            episodes.extend(dict(group=group, seed=seed, **r) for r in rows)
            data = np.load(run / "trajectories.npz")["xyz_ref"]
            assert data.shape == (200, 241, 6) and np.isfinite(data).all()
            if group == "PID":
                pid = data
            else:
                np.testing.assert_array_equal(data[:, 0], pid[:, 0])
                np.testing.assert_array_equal(data[:, :, 3:], pid[:, :, 3:])
            err = np.linalg.norm(data[:, 1:, :3] - data[:, 1:, 3:], axis=2)
            iae = err.sum(axis=1) / 30
            np.testing.assert_allclose(iae, [float(r["iae_ms"]) for r in rows], atol=1e-10)
            failed = np.array([int(r["failed"]) for r in rows], dtype=bool)
            for path, idx in zip((*PATHS, "both"), [slice(100), slice(100, 200), slice(None)]):
                values = iae[idx]
                ok = ~failed[idx]
                results.append(
                    {
                        "group": group,
                        "seed": seed,
                        "path": path,
                        "step": step,
                        "iae_ms": values.mean(),
                        "median_ms": np.median(values),
                        "mean_cm": 100 * err[idx].mean(),
                        "completion_pct": 100 * ok.mean(),
                        "failures": int((~ok).sum()),
                        "completed_iae_ms": values[ok].mean() if ok.any() else np.nan,
                        "completed_after_2s_cm": 100 * err[idx][ok, 60:].mean() if ok.any() else np.nan,
                    }
                )
    summary = []
    for group in TRACKING_GROUPS:
        for path in (*PATHS, "both"):
            subset = [r for r in results if r["group"] == group and r["path"] == path]
            row = {"group": group, "path": path, "models": len(subset)}
            for k in list(subset[0])[4:]:
                v = [r[k] for r in subset]
                row[k] = np.mean(v)
                row[k + "_sd"] = np.std(v, ddof=1) if len(v) > 1 else None
            summary.append(row)
    effects = []
    for path in (*PATHS, "both"):
        for seed in SEEDS:
            a, b, c, d = [
                r["iae_ms"]
                for r in results
                if r["path"] == path and r["seed"] == seed and r["group"] in REWARDS
            ]
            effects.append(
                {
                    "path": path,
                    "seed": seed,
                    "velocity_ms": ((b - a) + (d - c)) / 2,
                    "attitude_ms": ((c - a) + (d - b)) / 2,
                    "interaction_ms": d - c - b + a,
                }
            )
    for name, rows in [
        ("by_seed", results),
        ("summary", summary),
        ("episodes", episodes),
        ("validation", history),
        ("effects", effects),
    ]:
        write_rows(root / (name + ".csv"), rows)
    pairs = []
    for group in "ABCD":
        base = [r for r in episodes if r["group"] == "BC"]
        runs = [r for r in episodes if r["group"] == group]
        for name in (*PATHS, "both"):
            common = [
                (float(b["iae_ms"]), float(a["iae_ms"]))
                for b, a in zip(base, runs)
                if b["failed"] == a["failed"] == "0" and name in ("both", a["path"])
            ]
            bc, tuned = np.array(common).mean(axis=0)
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
    parser = result_parser(__doc__, advanced=True)
    args = parser.parse_args()
    compare_tracking(args.output)


if __name__ == "__main__":
    main()
