import json

import pytest

from gym_pybullet_drones.course.common import SEEDS, read_rows, write_rows
from scripts import ablation


def make_runs(root, task):
    if task == "tracking":
        factors = ("velocity_scale", "attitude_scale")
        variants = {"position": (0, 0), "velocity": (1, 0), "attitude": (0, 1), "full": (1, 1)}
        case_key, cases = "path", ("circle", "eight", "both")
    else:
        factors = ("wind_n", "mass_fraction")
        variants = {"clean": (0, 0), "wind": (.012, 0), "mass": (0, .1), "joint": (.012, .1)}
        case_key, cases = "scenario", ("clean", "wind", "mass", "joint", "stress")

    for index, (variant, values) in enumerate(variants.items()):
        run = root / variant
        rows = []
        for rank, seed in enumerate(reversed(SEEDS), start=1):
            folder = run / f"seed_{seed}"
            folder.mkdir(parents=True)
            config = dict(task=task, seed=seed, steps=2048, **dict(zip(factors, values)))
            if task == "challenge":
                config.update(domain=variant, source_model=str(run / "source"), source_sha256=f"source-{seed}")
            (folder / "config.json").write_text(json.dumps(config))

            for case in cases:
                header = {"seed": seed, case_key: case}
                error = seed + index * rank
                if task == "tracking":
                    rows.append(dict(**header, group="ppo", iae_ms=error, completion_pct=100 - error,
                                     tracking_success_pct=70 - error))
                else:
                    rows.append(dict(**header, method=variant, stage="best", xyz_cm=error, success_pct=100 - error))
                    rows.append(dict(**header, method=variant, stage="final", xyz_cm=999, success_pct=0))
        write_rows(run / "by_seed.csv", rows if index else list(reversed(rows)))


@pytest.mark.parametrize("task,variant,error", [("tracking", "full", "iae_ms"), ("challenge", "joint", "xyz_cm")])
def test_ablation_reports_paired_seed_differences(tmp_path, task, variant, error):
    make_runs(tmp_path, task)
    ablation.summarize_ablation(task, tmp_path)

    rows = read_rows(tmp_path / "ablation_by_seed.csv")
    assert {int(row["seed"]) for row in rows} == set(SEEDS)
    summary = [row for row in read_rows(tmp_path / "ablation_summary.csv") if row["variant"] == variant]
    assert len(summary) == (3 if task == "tracking" else 5)
    assert all(float(row[f"{error}_delta"]) == 6 for row in summary)
    assert all(float(row[f"{error}_delta_sd"]) == 3 for row in summary)
    if task == "tracking":
        assert all(float(row["tracking_success_pct_delta"]) == -6 for row in summary)
        assert all(float(row["tracking_success_pct_delta_sd"]) == 3 for row in summary)
        assert all("completion_pct" in row and "tracking_success_pct" in row for row in rows)


def test_ablation_reads_older_tracking_results(tmp_path):
    make_runs(tmp_path, "tracking")
    folder = tmp_path / "position"
    rows = read_rows(folder / "by_seed.csv")
    for row in rows:
        del row["tracking_success_pct"]
    write_rows(folder / "by_seed.csv", rows)

    with pytest.warns(UserWarning, match="tracking_success_pct"):
        ablation.summarize_ablation("tracking", tmp_path)
    summary = read_rows(tmp_path / "ablation_summary.csv")
    assert all("tracking_success_pct" not in row and "completion_pct" in row for row in summary)

    episodes = []
    for seed in SEEDS:
        for path, error in [("circle", 10), ("eight", 11)]:
            episodes.append(dict(group="ppo", seed=seed, path=path, steps=240, failed=0, after_2s_cm=error))
            episodes.append(dict(group="ppo", seed=seed, path=path, steps=100, failed=1, after_2s_cm=0))
    write_rows(folder / "episodes.csv", episodes)
    ablation.summarize_ablation("tracking", tmp_path)
    summary = read_rows(tmp_path / "ablation_summary.csv")
    rates = {row["path"]: float(row["tracking_success_pct"]) for row in summary if row["variant"] == "position"}
    assert rates == {"circle": 50, "eight": 0, "both": 25}


@pytest.mark.parametrize("task,variant,key,value", [
    ("tracking", "full", "steps", 4096),
    ("challenge", "joint", "source_sha256", "different-source"),
])
def test_ablation_rejects_unmatched_runs(tmp_path, task, variant, key, value):
    make_runs(tmp_path, task)
    path = tmp_path / variant / f"seed_{SEEDS[0]}" / "config.json"
    config = json.loads(path.read_text())
    path.write_text(json.dumps(dict(config, **{key: value})))

    with pytest.raises(ValueError, match=key):
        ablation.summarize_ablation(task, tmp_path)

    assert not (tmp_path / "ablation_summary.csv").exists()
