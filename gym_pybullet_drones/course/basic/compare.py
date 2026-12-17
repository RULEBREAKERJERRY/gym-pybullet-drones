"""Compare hover policies or summarize the BC and learning-rate experiments."""

import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np
import torch

from ..common import (
    BC_GROUPS,
    INTERVAL,
    RATES,
    SEEDS,
    STAGES,
    STEPS,
    TEST,
    VALIDATION_SEEDS,
    read_rows,
    result_parser,
    validation_steps,
    write_rows,
)
from .env import CourseHover, PIDPolicy
from .evaluate import evaluate, load_and_eval, rank, summarize

HOVER_METRICS = ("steady_xyz_mae_m", "steady_z_mae_m", "success_rate", "failure_rate", "mean_return")


def compare_hover(output, seeds):
    validations = {
        seed: json.loads((output / f"seed_{seed}" / "best_validation.json").read_text())
        for seed in seeds
    }
    candidate = min(seeds, key=lambda seed: rank(validations[seed]))
    pid = load_and_eval("pid", output / "pid")
    ppo = {}
    initialized = {}
    for seed in seeds:
        run = output / f"seed_{seed}"
        ppo[seed] = load_and_eval(run / "best_model.zip", run / "evaluation")
        config = json.loads((run / "config.json").read_text())
        if config.get("pid_warm_start"):
            initialized[seed] = load_and_eval(
                run / "initial_model.zip",
                run / "imitation_evaluation",
            )
    result = {
        "protocol": "local_holdout",
        "candidate_seed_chosen_on_validation": candidate,
        "candidate_checkpoint_steps": validations[candidate]["steps"],
        "candidate_checkpoint_path": f"seed_{candidate}/best_model.zip",
        "best_validation_by_training_seed": validations,
        "heldout_pid": pid,
        "heldout_ppo_by_training_seed": ppo,
        "heldout_imitation_only_by_training_seed": initialized,
        "heldout_ppo_across_training_seeds": {
            metric: {
                "mean": mean(ppo[seed][metric] for seed in seeds),
                "sample_std": stdev(ppo[seed][metric] for seed in seeds),
            }
            for metric in HOVER_METRICS
        },
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")

    env = CourseHover()
    try:
        pid_validation = summarize(evaluate(PIDPolicy(env), env, VALIDATION_SEEDS))
    finally:
        env.close()
    (output / "pid_validation.json").write_text(json.dumps(pid_validation, indent=2) + "\n")
    print(f"Local evaluation complete. Candidate from training seed {candidate}.")


BC_METRICS = ("success_pct", "failure_pct", "xyz_cm", "z_cm", "return", "flight_steps")


def read_json(path):
    return json.loads(path.read_text())


def check_run(run, group, seed):
    bc, init = BC_GROUPS[group]
    config = read_json(run / "config.json")
    expected = {
        "seed": seed,
        "learning_rate": 1e-4,
        "steps": STEPS,
        "eval_every": INTERVAL,
        "n_envs": 4,
        "n_steps": 512,
        "batch_size": 256,
        "n_epochs": 5,
        "pid_warm_start": bc,
        "validation_seeds": list(VALIDATION_SEEDS),
        "action_layout": "motor",
    }
    if (
        any(config[k] != v for k, v in expected.items())
        or config["policy_kwargs"]["log_std_init"] != init
        or read_json(run / "runtime.json")["completed_steps"] != STEPS
    ):
        raise ValueError(f"Incorrect training configuration: {run}")
    history = read_rows(run / "validation.csv")
    if [int(row["steps"]) for row in history] != validation_steps(STEPS, INTERVAL):
        raise ValueError(f"Missing validation checkpoints: {run}")
    best = min(history[1:], key=rank)
    if int(best["steps"]) != read_json(run / "best_validation.json")["steps"]:
        raise ValueError(f"Checkpoint selection mismatch: {run}")
    return history, int(best["steps"])


def metrics(row):
    return dict(
        success_pct=100 * float(row["success_rate"]),
        failure_pct=100 * float(row["failure_rate"]),
        xyz_cm=100 * float(row["steady_xyz_mae_m"]),
        z_cm=100 * float(row["steady_z_mae_m"]),
        **{"return": float(row["mean_return"])},
    )


def compare_bc(root):
    results, curves, summary, effects = [], [], [], []
    common_config = None
    for group, (bc, init) in BC_GROUPS.items():
        for seed in SEEDS:
            run = root / group / f"seed_{seed}"
            history, best = check_run(run, group, seed)
            config = read_json(run / "config.json")
            for k in ("pid_warm_start", "seed"):
                config.pop(k)
            config["policy_kwargs"].pop("log_std_init")
            if common_config is not None and config != common_config:
                raise ValueError(f"Uncontrolled configuration difference in {run}")
            common_config = config
            if group == "D":
                twin = root / "C" / run.name
                if read_json(run / "warm_start.json") != read_json(twin / "warm_start.json"):
                    raise ValueError(f"Unmatched BC pretraining in {run}")
            if group in ("B", "D"):
                twin = root / ("C" if bc else "A") / run.name
                if read_rows(run / "test_initial/episodes.csv") != read_rows(
                    twin / "test_initial/episodes.csv"
                ):
                    raise ValueError(f"Initial policies give different test results in {run}")
            meta = {"group": group, "seed": seed, "bc": bc, "log_std_init": init}
            for row in history:
                curves.append(dict(**meta, steps=int(row["steps"]), **metrics(row)))
            first = next((int(row["steps"]) for row in history if float(row["success_rate"]) == 1), None)
            for stage, step in zip(STAGES, [0, best, STEPS]):
                folder = run / f"test_{stage}"
                rows = read_rows(folder / "episodes.csv")
                if [int(row["episode_seed"]) for row in rows] != TEST:
                    raise ValueError(f"Test starts differ in {folder}")
                scores = metrics(read_json(folder / "summary.json"))
                for key, column, scale in (
                    ("success_pct", "success", 100),
                    ("failure_pct", "failed", 100),
                    ("xyz_cm", "steady_xyz_mae_m", 100),
                    ("z_cm", "steady_z_mae_m", 100),
                    ("return", "return", 1),
                ):
                    np.testing.assert_allclose(
                        scores[key], scale * mean(float(row[column]) for row in rows)
                    )
                reasons = Counter(row["failure_reason"] for row in rows)
                results.append(
                    dict(
                        **meta,
                        stage=stage,
                        steps=step,
                        first_full_validation=first,
                        tilt_failures=reasons["tilt_boundary"],
                        height_failures=reasons["height_boundary"],
                        lateral_failures=reasons["horizontal_boundary"],
                        flight_steps=mean(int(row["steps"]) for row in rows),
                        **scores,
                    )
                )
    for stage in STAGES:
        block = [row for row in results if row["stage"] == stage]
        for group, (bc, init) in BC_GROUPS.items():
            row = {"group": group, "bc": bc, "log_std_init": init, "stage": stage}
            for m in BC_METRICS:
                values = [r[m] for r in block if r["group"] == group]
                row[m + "_mean"], row[m + "_sd"] = mean(values), stdev(values)
            summary.append(row)
        for m in BC_METRICS:
            a, b, c, d = (np.array([r[m] for r in block if r["group"] == g]) for g in BC_GROUPS)
            for name, v in (
                ("BC_high", c - a),
                ("BC_low", d - b),
                ("low_std_no_BC", b - a),
                ("low_std_BC", d - c),
                ("interaction", (d - c) - (b - a)),
            ):
                effects.append(
                    dict(
                        stage=stage,
                        metric=m,
                        contrast=name,
                        mean=v.mean(),
                        sd=v.std(ddof=1),
                        **{f"seed_{s}": x for s, x in zip(SEEDS, v)},
                    )
                )
    for name, rows in (
        ("by_seed", results),
        ("validation", curves),
        ("summary", summary),
        ("effects", effects),
    ):
        write_rows(root / f"{name}.csv", rows)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def weights(path):
    with ZipFile(path) as archive:
        return torch.load(io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)


def test_scores(folder, stage):
    directory = folder / ("test_" + stage)
    episodes = read_rows(directory / "episodes.csv")
    assert [int(x["episode_seed"]) for x in episodes] == TEST
    metrics = json.loads((directory / "summary.json").read_text())
    scores = {}
    for label, column, field, scale in [
        ("xyz_cm", "steady_xyz_mae_m", "steady_xyz_mae_m", 100),
        ("z_cm", "steady_z_mae_m", "steady_z_mae_m", 100),
        ("success_pct", "success", "success_rate", 100),
        ("return", "return", "mean_return", 1),
    ]:
        mean = np.mean([float(x[column]) for x in episodes])
        np.testing.assert_allclose(mean, metrics[field], rtol=1e-10)
        scores[stage + "_" + label] = mean * scale
    return scores


def compare_lr(root):
    results, validation, updates = [], [], []
    for seed in SEEDS:
        baseline = root / "baseline" / f"seed_{seed}"
        initial = test_scores(baseline, "initial")
        source = baseline / "initial_model.zip"
        original = weights(source)
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        for rate in RATES:
            run = root / rate / baseline.name
            cfg = json.loads((run / "config.json").read_text())
            assert cfg["source_sha256"] == sha and cfg["seed"] == seed
            assert cfg["learning_rate"] == float(rate)
            loaded = weights(run / "initial_model.zip")
            assert loaded.keys() == original.keys() and all(
                torch.equal(original[k], loaded[k]) for k in original
            )
            assert json.loads((run / "runtime.json").read_text())["completed_steps"] == STEPS
            val = read_rows(run / "validation.csv")
            opt = read_rows(run / "updates.csv")
            assert [int(r["steps"]) for r in val] == validation_steps(STEPS, INTERVAL)
            assert [int(r["steps"]) for r in opt] == list(range(2048, STEPS + 1, 2048))
            assert all(float(r["optimizer_lr"]) == float(r["learning_rate"]) == float(rate) for r in opt)
            assert all(int(r["episodes"]) == 10 for r in val)
            best = min(val[1:], key=rank)
            assert int(best["steps"]) == json.loads((run / "best_validation.json").read_text())["steps"]
            keys = {"rate": rate, "seed": seed}
            validation.extend({**keys, **r} for r in val)
            updates.extend({**keys, **r} for r in opt)
            xyz = np.array([float(r["steady_xyz_mae_m"]) * 100 for r in val])
            row = dict(
                **keys,
                best_step=int(best["steps"]),
                **initial,
                **test_scores(run, "best"),
                **test_scores(run, "final"),
            )
            row.update(
                best_minus_bc_cm=row["best_xyz_cm"] - row["initial_xyz_cm"],
                final_minus_bc_cm=row["final_xyz_cm"] - row["initial_xyz_cm"],
                final_minus_best_cm=row["final_xyz_cm"] - row["best_xyz_cm"],
                val_best_cm=float(best["steady_xyz_mae_m"]) * 100,
                val_final_cm=xyz[-1],
                val_mean_cm=xyz[1:].mean(),
                val_temporal_sd_cm=xyz[1:].std(ddof=1),
                val_adjacent_change_cm=np.abs(np.diff(xyz)).mean(),
                mean_approx_kl=np.mean([float(r["approx_kl"]) for r in opt]),
                mean_clip_pct=np.mean([float(r["clip_fraction"]) for r in opt]) * 100,
                final_action_std=float(opt[-1]["std"]),
            )
            results.append(row)
    summary = []
    for rate in RATES:
        subset = [row for row in results if row["rate"] == rate]
        agg = {"rate": rate, "n_seeds": len(subset)}
        for key in list(subset[0])[3:]:
            values = np.array([row[key] for row in subset])
            agg[key] = values.mean()
            agg[key + "_sd"] = values.std(ddof=1)
        summary.append(agg)
    write_rows(root / "by_seed.csv", results)
    write_rows(root / "summary.csv", summary)
    write_rows(root / "validation.csv", validation)
    write_rows(root / "updates.csv", updates)


def main():
    parser = result_parser(__doc__, default=Path("results/ppo_hover"))
    parser.add_argument("--seeds", type=int, nargs="+", help="training seeds for hover")
    args = parser.parse_args()
    if args.experiment == "hover":
        seeds = args.seeds or SEEDS
        if len(set(seeds)) < 2 or len(set(seeds)) != len(seeds):
            parser.error("provide at least two distinct training seeds")
        compare_hover(args.output, seeds)
    elif args.seeds:
        parser.error("paired experiments use the fixed training seeds 11, 23, 37")
    elif args.experiment == "bc":
        compare_bc(args.output)
    else:
        compare_lr(args.output)


if __name__ == "__main__":
    main()
