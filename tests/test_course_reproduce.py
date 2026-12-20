"""Check the submission entry point without starting long training runs."""

import json
import sys

import pytest

from scripts import reproduce, run


def test_plan_dependencies(tmp_path):
    root = tmp_path / "output with spaces"
    trained = set()
    for module, *options in reproduce.plan(root, 2):
        if module != "scripts.run":
            continue
        args = run.parse_args(list(map(str, options)))
        assert args.jobs == 2
        if args.stage == "evaluate":
            assert args.output == root / "bc" and args.bc
            continue
        if args.source:
            assert args.source in trained
        assert args.output not in trained
        trained.add(args.output)
        args.output.mkdir(parents=True)
        (args.output / "experiment.json").write_text(json.dumps(dict(task=args.task, bc=args.bc)))
    assert len(trained) == 14  # BC plus 13 PPO groups.


def test_preview_and_existing_directory(tmp_path, monkeypatch, capsys):
    root = tmp_path / "run"
    argv = ["reproduce", "--output", str(root)]
    monkeypatch.setattr(sys, "argv", [*argv, "--dry-run"])
    reproduce.main()
    commands = capsys.readouterr().out.splitlines()
    assert len(commands) == 22
    assert "scripts.challenge_history" in commands[-1]
    assert not root.exists()
    root.mkdir()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        reproduce.main()
