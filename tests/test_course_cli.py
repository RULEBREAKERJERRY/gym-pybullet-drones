"""Check shared training options and the exact commands each batch launches."""

import json
from importlib.util import find_spec

import pytest

from gym_pybullet_drones.course.advanced import train as tracking
from gym_pybullet_drones.course.basic import train as hover
from gym_pybullet_drones.course.challenge import train as challenge
from gym_pybullet_drones.course.common import INTERVAL, SEEDS, STEPS
from scripts import run


@pytest.mark.parametrize("task", [hover, tracking, challenge])
def test_explicit_options(task):
    args, params = task.parse_args([
        "--seed", "11", "--source", "bc", "--output", "new", "--lr", "1e-3",
        "--log-std-init", "-2.75", "--velocity-scale", "0", "--attitude-scale", "0.5",
    ])
    assert (args.steps, args.eval_every) == (STEPS, INTERVAL)
    assert params["learning_rate"] == 1e-3
    assert params["policy_kwargs"]["log_std_init"] == -2.75
    assert (args.velocity_scale, args.attitude_scale) == (0, 0.5)


@pytest.mark.parametrize(
    "task,options",
    [
        (hover, ["--lr", "0"]),
        (hover, ["--velocity-scale", "-1"]),
        (hover, ["--source", "bc", "--bc"]),
        (hover, ["--action-layout", "mixed", "--bc"]),
        (hover, ["--bc", "--steps", "2048"]),
        (tracking, ["--bc"]),
        (tracking, ["--source", "bc", "--steps", "1"]),
        (tracking, ["--source", "bc", "--attitude-scale", "nan"]),
        (tracking, ["--source", "bc", "--log-std-init", "inf"]),
        (challenge, []),
        (challenge, ["--source", "hover", "--wind-n", "-0.1"]),
        (challenge, ["--source", "hover", "--mass-fraction", "1"]),
        (hover, ["--wind-n", "0.01"]),
    ],
)
def test_invalid_options(task, options):
    with pytest.raises(SystemExit) as error:
        task.parse_args(["--seed", "11", "--output", "unused", *options])
    assert error.value.code == 2


def test_ppo_defaults_from_scratch():
    argv = ["--seed", "11", "--output", "new"]
    baseline, baseline_params = hover.parse_args(argv)
    args, params = tracking.parse_args(argv)
    assert params == baseline_params
    assert args.source is None and not args.bc
    assert (baseline.steps, baseline.velocity_scale, baseline.attitude_scale) == (524288, 1, 1)
    assert (args.steps, args.velocity_scale, args.attitude_scale) == (1048576, 1, 1)
    assert args.action_layout == baseline.action_layout == "motor"
    assert args.eval_every == baseline.eval_every == 32768
    assert (args.learning_rate, args.log_std_init) == (3e-4, -1.5)


def test_tracking_baseline_overrides():
    args, _ = tracking.parse_args([
        "--seed", "11", "--output", "new", "--steps", "2048",
        "--velocity-scale", "0.5", "--attitude-scale", "1",
    ])
    assert (args.steps, args.velocity_scale, args.attitude_scale) == (2048, 0.5, 1)


@pytest.mark.parametrize("task,transfer,steps,scale", [
    ("hover", False, 524288, 1),
    ("hover", True, 262144, 1),
    ("tracking", False, 1048576, 1),
    ("tracking", True, 262144, 1),
    ("challenge", True, 262144, 1),
])
def test_batch_stages(monkeypatch, tmp_path, task, transfer, steps, scale):
    calls = []
    package = run.PACKAGES[task]
    trainer = {"hover": hover, "tracking": tracking, "challenge": challenge}[task]
    out = tmp_path / "result"

    def record(module, *argv, **kwargs):
        calls.append((module, argv))
        if module.endswith(".train"):
            args, _ = trainer.parse_args(list(map(str, argv)))
            assert args.learning_rate == 1e-3
            assert args.steps == steps
            assert args.velocity_scale == args.attitude_scale == scale
            assert args.output == out and args.task == task
            assert bool(args.source) == transfer
            config = {}
            seed = f"seed_{args.seed}"
            if transfer:
                model = "best_model.zip" if task == "challenge" else "initial_model.zip"
                assert (args.source / seed / model).is_file()
                config["source_model"] = model
            if task == "challenge":
                assert (args.wind_n, args.mass_fraction) == (.007, .06)
            (out / seed).mkdir()
            (out / seed / "config.json").write_text(json.dumps(config))

    monkeypatch.setattr(run, "launch", record)
    shared = ["--task", task, "--output", str(out), "--jobs", "1"]
    train = [*shared, "--stage", "train", "--lr", "1e-3"]
    if transfer:
        source = tmp_path / "source"
        for path in run.source_files(source, challenge=task == "challenge"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        train.extend(["--source", str(source)])
    if task == "challenge":
        train.extend(["--wind-n", ".007", "--mass-fraction", ".06"])
    run.run_experiment(run.parse_args(train))
    assert [m for m, _ in calls] == [package + ".train"] * len(SEEDS)
    calls.clear()
    evaluate = [*shared, "--stage", "evaluate"]
    run.run_experiment(run.parse_args(evaluate))
    modules = [m for m, _ in calls]
    assert all(find_spec(module) for module in set(modules))
    assert package + ".train" not in modules
    assert modules[-2:] == [package + ".compare", "scripts." + trainer.__package__.split(".")[-1] + ".plot"]
    if task == "tracking":
        assert modules.count(package + ".evaluate") == (7 if transfer else 4)
        assert sum("--raw-attitude" in argv for _, argv in calls) == (3 if transfer else 0)
        for _, argv in calls:
            if "--run" in argv:
                assert argv[argv.index("--stage") + 1:] == (("initial", "best") if transfer else ("best",))
    elif task == "challenge":
        assert "--batch" in calls[0][1]
    for extra in (["--task", "tracking" if task == "hover" else "hover"], ["--lr", "1e-3"]):
        with pytest.raises(SystemExit):
            run.parse_args(evaluate + extra)


def test_bc_skips_ppo_and_reports(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(run, "launch", lambda module, *args, **kwargs: calls.append((module, args)))
    run.run_experiment(run.parse_args(["--task", "hover", "--bc", "--output", str(tmp_path/"bc")]))
    assert len(calls) == len(SEEDS)
    for module, args in calls:
        assert module == run.BASIC + ".train"
        opts, _ = hover.parse_args(list(map(str, args)))
        assert opts.bc and opts.source is None
    calls.clear()
    run.run_experiment(run.parse_args(["--task", "hover", "--stage", "evaluate", "--output", str(tmp_path/"bc")]))
    assert len(calls) == len(SEEDS)
    assert all(m == run.BASIC + ".evaluate" and args[-1] == "initial" for m, args in calls)


def test_source_defaults():
    for task in (hover, tracking, challenge):
        args, _ = task.parse_args(["--seed", "11", "--output", "new", "--source", "source"])
        assert args.learning_rate == 1e-5
        assert (args.steps, args.eval_every) == (262144, 16384)
        if task is challenge:
            assert args.log_std_init is None
            assert (args.wind_n, args.mass_fraction) == (.012, .10)
            assert (args.velocity_scale, args.attitude_scale) == (1, 1)
        else:
            assert args.log_std_init == (-4.6 if task is tracking else -3.5)
            assert (args.velocity_scale, args.attitude_scale) == (1, 1)


@pytest.mark.parametrize("profile, noise", [("original", -3.5), ("optimized", -4.6)])
def test_transfer_profile_forwarded(profile, noise):
    flags = ["--task", "tracking", "--output", "new", "--tracking-profile", profile]
    with pytest.raises(SystemExit):
        run.parse_args(flags)
    batch = run.parse_args([*flags, "--source", "bc"])
    args, params = tracking.parse_args(["--output", "new", "--seed", "11", "--source", "bc",
                                        *map(str, run.training_flags(batch))])
    assert args.tracking_profile == profile
    assert params["policy_kwargs"]["log_std_init"] == noise
