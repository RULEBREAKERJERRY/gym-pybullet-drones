"""Verify paired starts, physical disturbances, weights and checkpoint selection."""
import argparse
from collections import Counter
import hashlib
import io
import json
from zipfile import ZipFile
from pathlib import Path

import numpy as np
import torch

from ..basic.evaluate import rank
from ..common import SEEDS, TEST, read_rows, validation_steps, write_rows
from .env import SCENARIOS
from .train import expand_inputs
from .evaluate import cases, policy_folder, training_domain

FIELDS = ("xyz_cm", "xy_cm", "z_cm", "success_pct", "failure_pct", "p95_cm", "mean_return")


def read_json(path):
    return json.loads(path.read_text())


def weights(path):
    with ZipFile(path) as archive:
        return torch.load(io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)


def check_training(root, domain):
    validation, steps = [], {}
    for seed in SEEDS:
        reference = root/"source"/f"seed_{seed}"/"best_model.zip"
        original = weights(reference)
        run = root / f"seed_{seed}"
        cfg = read_json(run/"config.json")
        assert cfg["domain"] == domain and cfg["seed"] == seed
        assert cfg["source_sha256"] == hashlib.sha256(reference.read_bytes()).hexdigest()
        budget = cfg["steps"]
        assert read_json(run/"runtime.json")["completed_steps"] == budget
        steps[domain, seed, "final"] = budget
        initial = weights(run/"initial_model.zip")
        expected = original.copy()
        if cfg.get("integral_obs"):
            expand_inputs(expected)
        std = cfg.get("policy_kwargs", {}).get("log_std_init")
        if std is not None:
            expected["log_std"] = torch.full_like(expected["log_std"], std)
        assert all(torch.equal(initial[k], v) for k, v in expected.items())
        rows = read_rows(run/"validation.csv")
        assert [int(r["steps"]) for r in rows] == validation_steps(budget, cfg["eval_every"])
        best = min(rows[1:], key=rank)
        steps[domain, seed, "best"] = int(best["steps"])
        assert steps[domain, seed, "best"] == read_json(run/"best_validation.json")["steps"]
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
    domain = training_domain(root)
    methods = ("pid", "source", domain)
    steps = check_training(root, domain)
    paired, by_seed, episodes, summary = {}, [], [], []
    for method, seed, stage, scenario in cases(domain):
        folder = policy_folder(root, domain, method, seed) / f"test_{stage}"
        rows = read_rows(folder/f"{scenario}.csv")
        data = np.load(folder/f"{scenario}.npz")
        check_pairing(rows, data["errors"], data["initial"], scenario, paired)
        tick = steps.get((method, seed, stage), 0)
        by_seed.append(dict(method=method, seed=seed, stage=stage, scenario=scenario, extra_steps=tick,
                            **scores(rows)))
        episodes.extend(rows)
    for stage, scenarios, policies in [("best", SCENARIOS, methods), ("final", ("joint",), (domain,))]:
        for scenario in scenarios:
            for method in policies:
                key = dict(method=method, stage=stage, scenario=scenario)
                block = [r for r in by_seed if all(r[k]==v for k,v in key.items())]
                assert [r["seed"] for r in block] == ([0] if method=="pid" else list(SEEDS))
                row = dict(**key, models=len(block))
                for field in FIELDS:
                    values = np.array([r[field] for r in block])
                    row[field] = values.mean()
                    row[field+"_sd"] = values.std(ddof=1) if len(values)>1 else None
                summary.append(row)
    for name, rows in [("summary",summary),("by_seed",by_seed),("episodes",episodes)]:
        write_rows(root/f"{name}.csv",rows)
    stress = []
    for method in methods:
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
