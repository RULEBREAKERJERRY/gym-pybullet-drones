"""Verify paired starts, physical disturbances, weights and checkpoint selection."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from ..basic.compare import read_json, weights
from ..basic.evaluate import rank
from ..common import INTERVAL, SEEDS, STEPS, TEST, read_rows, validation_steps, write_rows
from .env import DOMAINS, SCENARIOS
from .evaluate import METHODS, cases

FIELDS = ("xyz_cm", "xy_cm", "z_cm", "success_pct", "failure_pct", "p95_cm", "mean_return")


def check_training(root):
    validation, steps = [], {}
    for seed in SEEDS:
        reference = root/"source"/f"seed_{seed}"/"best_model.zip"
        original = weights(reference)
        first = None
        for domain in DOMAINS:
            run = root/domain/f"seed_{seed}"
            cfg = read_json(run/"config.json")
            assert cfg["domain"] == domain and cfg["seed"] == seed
            assert cfg["source_sha256"] == hashlib.sha256(reference.read_bytes()).hexdigest()
            assert read_json(run/"runtime.json")["completed_steps"] == STEPS
            initial = weights(run/"initial_model.zip")
            assert all(torch.equal(initial[k], v) for k,v in original.items())
            rows = read_rows(run/"validation.csv")
            assert [int(r["steps"]) for r in rows] == validation_steps(STEPS, INTERVAL)
            if first is None:
                first = rows[0]
            assert first == rows[0]
            best = min(rows[1:], key=rank)
            steps[domain,seed] = int(best["steps"])
            assert steps[domain,seed] == read_json(run/"best_validation.json")["steps"]
            validation.extend(dict(method=domain, seed=seed, **r) for r in rows)
    write_rows(root/"validation.csv", validation)
    return steps


def check_pairing(rows, path, initial, scenario, paired):
    assert [int(r["episode_seed"]) for r in rows] == TEST
    assert path.shape == (len(TEST), 241, 3) and np.isfinite(path).all()
    assert initial.shape == (len(TEST), 12)
    np.testing.assert_array_equal(initial, paired.setdefault("starts", initial))
    np.testing.assert_array_equal(path[:, 0], initial[:,:3])
    conditions = np.array([[float(r[k]) for k in ("mass_kg", "wind_n", "direction_rad",
                                                  "frequency_hz", "phase_rad")] for r in rows])
    np.testing.assert_array_equal(conditions, paired.setdefault(scenario, conditions))
    np.testing.assert_array_equal(conditions[:,2:], paired.setdefault("gust", conditions[:,2:]))
    if scenario in ("wind", "joint"):
        np.testing.assert_array_equal(conditions[:,1], paired.setdefault("force", conditions[:,1]))
    if scenario in ("mass", "joint"):
        np.testing.assert_array_equal(conditions[:,0], paired.setdefault("weight", conditions[:,0]))
    errors = path[:,-60:]
    for key, values in [("steady_xyz_mae_m", np.abs(errors).mean(axis=(1,2))),
                        ("steady_z_mae_m", np.abs(errors[:,:,2]).mean(axis=1))]:
        np.testing.assert_allclose(values, [float(r[key]) for r in rows], rtol=1e-6, atol=1e-9)
    ok = (np.linalg.norm(errors,axis=2).max(axis=1) <= .10) & np.array([r["failed"]=="0" for r in rows])
    np.testing.assert_array_equal(ok, [int(r["success"]) for r in rows])


def scores(rows):
    def values(key):
        return np.array([float(r[key]) for r in rows])
    return dict(xyz_cm=100*values("steady_xyz_mae_m").mean(), xy_cm=100*values("steady_xy_mae_m").mean(),
                z_cm=100*values("steady_z_mae_m").mean(), success_pct=100*values("success").mean(),
                failure_pct=100*values("failed").mean(), p95_cm=100*np.percentile(values("steady_xyz_mae_m"),95),
                mean_return=values("return").mean())


def compare(root):
    steps = check_training(root)
    paired, by_seed, episodes, summary, effects = {}, [], [], [], []
    for method, seed, stage, scenario in cases():
        folder = root/method/f"seed_{seed}"/f"test_{stage}"
        rows = read_rows(folder/f"{scenario}.csv")
        data = np.load(folder/f"{scenario}.npz")
        check_pairing(rows, data["errors"], data["initial"], scenario, paired)
        tick = STEPS if stage == "final" else steps.get((method,seed),0)
        by_seed.append(dict(method=method, seed=seed, stage=stage, scenario=scenario, extra_steps=tick,
                            **scores(rows)))
        episodes.extend(rows)
    for stage, scenarios, methods in [("best", SCENARIOS, METHODS), ("final", ("joint",), DOMAINS)]:
        for scenario in scenarios:
            blocks = {}
            for method in methods:
                key = dict(method=method, stage=stage, scenario=scenario)
                block = [r for r in by_seed if all(r[k]==v for k,v in key.items())]
                assert [r["seed"] for r in block] == ([0] if method=="pid" else list(SEEDS))
                row = dict(**key, models=len(block))
                blocks[method] = {}
                for field in FIELDS:
                    values = np.array([r[field] for r in block])
                    blocks[method][field] = values
                    row[field] = values.mean()
                    row[field+"_sd"] = values.std(ddof=1) if len(values)>1 else None
                summary.append(row)
            for field in ("xyz_cm", "success_pct", "xy_cm", "z_cm"):
                a,b,c,d = [blocks[g][field] for g in DOMAINS]
                contrasts = dict(wind_effect=(b-a+d-c)/2, mass_effect=(c-a+d-b)/2,
                                 interaction=d-c-b+a, joint_minus_clean=d-a)
                if stage == "best":
                    contrasts["joint_minus_source"] = d-blocks["source"][field]
                for contrast, delta in contrasts.items():
                    effects.append(dict(scenario=scenario, stage=stage, metric=field, contrast=contrast,
                                        mean=delta.mean(), sd=delta.std(ddof=1),
                                        **{f"seed_{s}": v for s,v in zip(SEEDS,delta)}))
    for name, rows in [("summary",summary),("by_seed",by_seed),("effects",effects),("episodes",episodes)]:
        write_rows(root/f"{name}.csv",rows)
    stress = []
    for method in METHODS:
        block = [r for r in episodes if r["scenario"]=="stress" and r["method"]==method]
        for mass in ("light", "heavy"):
            for wind in ("lower", "upper"):
                subset = [r for r in block if (float(r["mass_kg"]) < .027) == (mass=="light")
                          and (float(r["wind_n"]) < .018) == (wind=="lower")]
                stress.append(dict(method=method, mass=mass, wind=wind, episodes=len(subset),
                                   successes=sum(int(r["success"]) for r in subset), **scores(subset)))
    write_rows(root/"stress_bins.csv",stress)
    failures = Counter((r["method"],r["scenario"],r["stage"],r["failure_reason"] or "outside_10cm")
                       for r in episodes if not int(r["success"]))
    print(len(episodes), "tests", failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    compare(parser.parse_args().output)
