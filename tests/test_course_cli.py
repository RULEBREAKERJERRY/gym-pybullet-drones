"""Regression tests for task entry points without launching full PPO experiments."""

import sys
from importlib.util import find_spec

import pytest

from gym_pybullet_drones.course.advanced import train as tracking
from gym_pybullet_drones.course.basic import train as hover
from gym_pybullet_drones.course.common import INTERVAL, STEPS
from scripts import run


@pytest.mark.parametrize(
    "group, warm, std", [("A", False, -1.5), ("B", False, -3.5), ("C", True, -1.5), ("D", True, -3.5)]
)
def test_bc_preset(monkeypatch, group, warm, std):
    monkeypatch.setattr(sys, "argv", ["train", "--experiment", "bc", "--group", group, "--seed", "11"])
    args, params = hover.parse_args()
    assert args.pid_warm_start is warm
    assert params["policy_kwargs"]["log_std_init"] == std
    assert params["learning_rate"] == 1e-4
    assert (args.steps, args.eval_every) == (STEPS, INTERVAL)


@pytest.mark.parametrize(
    "task,options",
    [
        (hover, ["--experiment", "bc"]),
        (hover, ["--experiment", "lr", "--learning-rate", "1e-5"]),
        (hover, ["--experiment", "bc", "--group", "A", "--pid-warm-start"]),
        (tracking, ["--group", "BC", "--steps", "2048"]),
        (tracking, ["--group", "A", "--steps", "1"]),
    ],
)
def test_invalid_options(monkeypatch, task, options):
    monkeypatch.setattr(sys, "argv", ["train", "--seed", "11", "--output", "unused", *options])
    with pytest.raises(SystemExit) as error:
        task.parse_args()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "experiment,task,trains,tests",
    [
        ("bc", "basic", 12, 12),
        ("lr", "basic", 12, 15),
        ("tracking", "advanced", 15, 19),
    ],
)
def test_batch_entry_points(monkeypatch, tmp_path, experiment, task, trains, tests):
    calls = []
    monkeypatch.setattr(run, "launch", lambda module, *args, **kwargs: calls.append((module, args)))
    run.run_experiment(experiment, tmp_path, jobs=1)
    modules = [module for module, _ in calls]
    prefix = "gym_pybullet_drones.course." + task
    assert modules.count(prefix + ".train") == trains
    assert modules.count(prefix + ".evaluate") == tests
    assert modules[-2:] == [prefix + ".compare", f"scripts.{task}.plot"]
    assert all(find_spec(module) for module in set(modules))
    for module, args in calls:
        if module.endswith(".train"):
            monkeypatch.setattr(sys, "argv", [module, *map(str, args)])
            parsed, params = (hover if task == "basic" else tracking).parse_args()
            assert parsed.experiment == experiment
            if experiment == "lr":
                assert params["learning_rate"] == float(args[args.index("--learning-rate") + 1])
        if module.endswith(".evaluate") and "--run" in args:
            stages = args[args.index("--stage") + 1 :]
            if experiment == "bc":
                assert stages == ("initial", "best", "final")
            elif experiment == "lr":
                assert stages == ("best", "final")
            else:
                assert stages == (("initial",) if args[1].parent.name == "BC" else ("best",))
