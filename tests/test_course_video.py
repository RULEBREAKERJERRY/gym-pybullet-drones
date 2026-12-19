"""Check video replay against the course evaluators without needing FFmpeg."""

import json
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from gym_pybullet_drones.course import recording
from gym_pybullet_drones.course.advanced import evaluate as tracking
from gym_pybullet_drones.course.advanced.env import CourseTracking, TrackingPID
from gym_pybullet_drones.course.advanced.video import best_ppo as best_tracking_ppo
from gym_pybullet_drones.course.basic.env import CourseHover, PIDPolicy
from gym_pybullet_drones.course.basic.evaluate import evaluate
from gym_pybullet_drones.course.basic.video import best_ppo
from gym_pybullet_drones.course.challenge import video as challenge
from gym_pybullet_drones.course.challenge.env import RobustHover
from gym_pybullet_drones.course.common import read_rows, write_rows
from gym_pybullet_drones.course.recording import Clip, replay


@pytest.mark.parametrize("factory, fps", [(CourseHover, 15), (lambda: RobustHover("stress"), 30)])
def test_hover_replay_matches_evaluation(factory, fps):
    with closing(factory()) as env:
        policy = PIDPolicy(env)
        expected, = evaluate(policy, env, [2000])
        frames = []
        clip = Clip(env, policy, "PID", 2000, scenario=getattr(env, "domain", ""))
        score, passed = replay(clip, fps, lambda ref, xyz, failed: frames.append(len(xyz) - 1))
        assert frames == list(range(30 // fps, 241, 30 // fps))
        assert score == pytest.approx(expected["steady_xyz_mae_m"], abs=1e-6)
        assert clip.height_mae_m == pytest.approx(expected["steady_z_mae_m"], abs=1e-6)
        assert passed == bool(expected["success"])


def test_best_pure_ppo_uses_validation_and_training_seed(tmp_path):
    for folder, seed, success, mae, warm in [
        ("basic_ppo", 11, 1, .005, False),
        ("basic_ppo_other", 11, .9, .001, False),
        ("ablation/basic_ppo_tuned", 11, 1, .004, False),
        ("basic_ppo_bc", 11, 1, .002, True),
        ("basic_ppo", 23, 1, .003, False),
    ]:
        run = tmp_path / folder / f"seed_{seed}"
        run.mkdir(parents=True)
        (run / "best_model.zip").touch()
        (run / "config.json").write_text(json.dumps({"source_model": "bc" if warm else None}))
        (run / "best_validation.json").write_text(json.dumps(
            {"success_rate": success, "steady_xyz_mae_m": mae}))
    assert best_ppo(tmp_path, 11) == tmp_path / "ablation/basic_ppo_tuned"


def test_basic_ranking_groups_by_seed_and_sorts_by_xyz(monkeypatch):
    labels = []
    monkeypatch.setattr(recording, "text", lambda draw, x, y, value, *args: labels.append(value))
    clips, scores = [], []
    for method, errors in [("PID", (7, 3)), ("PPO", (4, 5)), ("BC + PPO", (1, 2))]:
        for seed, error in zip((2000, 3000), errors):
            clip = Clip(None, None, method, seed)
            clip.height_mae_m = (8-error)/1000
            clips.append(clip)
            scores.append((error/1000, True))
    recording.summary("Hover", clips, scores)
    assert [label for label in labels if label in ("PID", "PPO", "BC + PPO")] == [
        "BC + PPO", "PPO", "PID", "BC + PPO", "PID", "PPO"]
    assert [label for label in labels if label.startswith("TEST SEED")] == [
        "TEST SEED   2000", "TEST SEED   3000"]
    assert "达标" not in labels and "Pass" not in labels


def test_tracking_replay_checks_the_selected_path_and_episode(tmp_path):
    with closing(CourseTracking()) as env:
        policy = TrackingPID(env)
        tracking.evaluate(policy, env, [2000, 3000], tmp_path)
        clip = Clip(env, policy, "PID", 3000, path="eight",
                    scores=tmp_path / "episodes.csv", trace=tmp_path / "trajectories.npz")
        score, passed = replay(clip, 15, lambda *_: None)
        assert passed
        with np.load(clip.trace) as data:
            trajectory = data["xyz_ref"][3, 1:]
            error = np.abs(trajectory[:, :3] - trajectory[:, 3:])
        assert clip.xyz_mae_m == pytest.approx(error.mean())
        assert clip.height_mae_m == pytest.approx(error[:, 2].mean())
        write_rows(clip.scores, [dict(path="eight", episode_seed=3000, steps=240, iae_ms=score + 1)])
        with pytest.raises(ValueError, match="Replay disagrees"):
            replay(clip, 15, lambda *_: None)


def test_tracking_ppo_prefers_fewer_failures_then_lower_iae(tmp_path):
    for name, failures, iae, source in [
        ("advanced_ppo", 1, .01, None),
        ("advanced_ppo_position", 0, .30, None),
        ("ablation/advanced_ppo_tuned", 0, .25, None),
        ("advanced_ppo_warm", 0, .10, "bc"),
    ]:
        run = tmp_path / name / "seed_11"
        run.mkdir(parents=True)
        (run / "best_model.zip").touch()
        (run / "config.json").write_text(json.dumps({"source_model": source}))
        (run / "best_validation.json").write_text(json.dumps({"failures": failures, "iae_ms": iae}))
    assert best_tracking_ppo(tmp_path, 11) == tmp_path / "ablation/advanced_ppo_tuned"


def test_tracking_result_pages_group_paths_and_seeds(monkeypatch):
    labels = []
    monkeypatch.setattr(recording, "text", lambda draw, x, y, value, *args: labels.append(value))
    clips, scores = [], []
    for seed in (2000, 3000):
        for path in ("circle", "eight"):
            for i, method in enumerate(("PID", "PPO", "BC + PPO")):
                clip = Clip(None, None, method, seed, path=path)
                clip.xyz_mae_m = (.003 - .001*i) if path == "circle" else (.001 + .001*i)
                clip.height_mae_m = .0005
                clips.append(clip)
                scores.append((.125, True))
    pages = recording.result_pages("Tracking", clips, scores)
    for scene, order in [(clips[0].scene, ["BC + PPO", "PPO", "PID"]),
                         (clips[3].scene, ["PID", "PPO", "BC + PPO"])]:
        labels.clear()
        assert next(pages).size == recording.SIZE
        assert [v for v in labels if "TEST SEED" in v] == [
            f"{scene}   /   TEST SEED 2000", f"{scene}   /   TEST SEED 3000"]
        assert [v for v in labels if v in order] == order * 2
        assert labels.count("125.000") == labels.count("0.500") == 6
        assert "完成" not in labels and "Complete" not in labels
    assert next(pages, None) is None


def test_tracking_frame_units_and_labels(monkeypatch):
    clip = Clip(SimpleNamespace(CTRL_FREQ=30), None, "PPO", 3000, path="circle")
    labels = []
    monkeypatch.setattr(recording, "text", lambda draw, x, y, value, *args: labels.append(value))
    monkeypatch.setattr(recording, "camera", lambda *_: recording.Image.new("RGB", recording.VIEW))
    ref = np.zeros((241, 3))
    xyz = np.tile([.003, .004, 0], (31, 1))
    xyz[0] = 0
    recording.flight_frame(clip, "Tracking", 5, 12, 11, ref, xyz, None)
    assert {"Tracking", "1.0x", "5.000 mm", "5.000 mm·s"}.issubset(labels)
    assert any("TEST SEED   3000" in label and "TRAIN SEED   11" in label for label in labels)
    assert all("CF2X" not in label and "PYBULLET" not in label for label in labels)


def test_challenge_pid_uses_each_disturbed_env_and_its_saved_evaluation(tmp_path, monkeypatch):
    (tmp_path / "seed_11").mkdir()
    (tmp_path / "seed_11/config.json").write_text('{"domain": "joint"}')
    monkeypatch.setattr(challenge.PPO, "load", lambda path, device: path)

    def inspect(args, name, title, clips):
        assert name == "challenge" and len(clips) == 12
        for index, domain in enumerate(("wind", "mass", "joint", "stress")):
            pid, source, tuned = clips[3*index:3*index+3]
            assert pid.env is source.env is tuned.env
            assert pid.episode == source.episode == tuned.episode == 2000
            assert pid.env.domain == domain
            assert isinstance(pid.policy, PIDPolicy) and pid.policy.env is pid.env
            assert pid.scores == tmp_path / "pid/seed_0/test_best" / f"{domain}.csv"
            assert pid.trace == pid.scores.with_suffix(".npz")
            assert source.policy == tmp_path / "source/seed_11/best_model.zip"
            assert tuned.policy == tmp_path / "seed_11/best_model.zip"

    monkeypatch.setattr(challenge, "render_movie", inspect)
    challenge.render(SimpleNamespace(output=tmp_path, seed=11, episode_seed=2000))


def test_challenge_ranks_each_disturbance_separately(monkeypatch):
    labels = []
    monkeypatch.setattr(recording, "text", lambda draw, x, y, value, *args: labels.append(value))
    clips, scores = [], []
    methods = ["PID", "Source", "Tuned"]
    for i, label in enumerate(methods):
        for j, scenario in enumerate(("Wind", "Mass", "Combined", "Stress")):
            clip = Clip(None, None, label, 2000, scenario=scenario)
            clip.height_mae_m = .001
            clip.peak_distance_m = .125
            clips.append(clip)
            scores.append(((i if j % 2 == 0 else 2-i) * .01, False))
    pages = recording.result_pages("Challenge", clips, scores)
    for first, second in [("Wind", "Mass"), ("Combined", "Stress")]:
        labels.clear()
        assert next(pages).size == recording.SIZE
        assert [v for v in labels if "TEST SEED" in v] == [
            f"{first}   /   TEST SEED 2000", f"{second}   /   TEST SEED 2000"]
        assert [v for v in labels if v in methods] == methods + methods[::-1]
        assert labels.count("125.000") == 6
        assert not {"达标", "未达标", "Pass", "Miss"}.intersection(labels)
    assert next(pages, None) is None

def test_completed_tracking_can_miss_the_reference(tmp_path, monkeypatch):
    with closing(CourseTracking()) as env:
        policy = TrackingPID(env)
        control = policy.controller.computeControlFromState

        def fly_above_eight(*args, target_pos, **kwargs):
            if env.path == "eight":
                target_pos = target_pos + [0, 0, 0.2]
            return control(*args, target_pos=target_pos, **kwargs)

        monkeypatch.setattr(policy.controller, "computeControlFromState", fly_above_eight)
        metrics = tracking.evaluate(policy, env, [2000], tmp_path)
        assert metrics["circle_completion_pct"] == metrics["eight_completion_pct"] == 100
        assert metrics["circle_tracking_success_pct"] == 100
        assert metrics["eight_tracking_success_pct"] == 0
        assert metrics["tracking_success_pct"] == 50
        rows = read_rows(tmp_path / "episodes.csv")
        assert [row["tracking_success"] for row in rows] == ["1", "0"]
        clip = Clip(env, policy, "offset", 2000, path="eight", scores=tmp_path / "episodes.csv")
        _, passed = replay(clip, 15, lambda *_: None)
        assert not passed


def test_early_termination_holds_position():
    class StopImmediately:
        def predict(self, obs, deterministic):
            return np.zeros(4), None

    with closing(CourseHover()) as env:
        env.failure_reason = lambda: "forced failure"
        frames = []
        _, passed = replay(Clip(env, StopImmediately(), "test", 2000), 15,
                           lambda ref, xyz, failed: frames.append((xyz[-1].copy(), failed)))
        assert not passed
        assert len(frames) == 120
        assert all(step == 1 and np.array_equal(pos, frames[0][0]) for pos, step in frames)


@pytest.mark.parametrize("detail, expected", [
    (False, ["5.000 mm", "-4.000 mm"]),
    (True, ["2.333 mm", "5.000 mm"]),
])
def test_hover_layout_and_millimetres(monkeypatch, detail, expected):
    clip = Clip(SimpleNamespace(CTRL_FREQ=30), None, "PID", 2000)
    ref = np.zeros((241, 3))
    xyz = ref.copy()
    xyz[180, 0] = .1  # The plotted 6 s boundary is excluded from the steady-state metrics.
    xyz[181:] = [.003, 0, -.004]
    viewport = recording.Image.new("RGB", recording.VIEW, "red")
    monkeypatch.setattr(recording, "camera", lambda *_: viewport)
    metrics = []

    def capture(draw, x, y, value, *args):
        if x == 1212 and y in (533, 589):
            metrics.append(value)

    monkeypatch.setattr(recording, "text", capture)
    frame = recording.flight_frame(clip, "Hover", 1, 8, 11, ref, xyz, None, detail=detail)
    assert frame.crop((36, 120, 804, 632)) == viewport
    assert metrics == expected


@pytest.mark.parametrize("fps", [15, 30])
def test_single_hover_timing_and_detail(monkeypatch, fps):
    frames = []

    def frame(clip, title, number, count, seed, ref, xyz, failed, *, detail=False):
        if detail:
            assert len(xyz) == len(ref)
            return None
        return len(xyz) - 1

    def write(step, count, preview=False):
        assert preview == (step == 15)
        frames.extend([step] * count)

    monkeypatch.setattr(recording, "flight_frame", frame)
    with closing(RobustHover("joint")) as env:
        clip = Clip(env, PIDPolicy(env), "PID", 2000)
        recording.render_hover(SimpleNamespace(fps=fps, seed=11), "Hover", 1, 8, clip, write)
    assert frames[:4*fps] == np.repeat(np.arange(1, 61), fps//15).tolist()
    assert frames[4*fps:10*fps] == list(range(60 + 30//fps, 241, 30//fps))
    assert frames[10*fps:] == [None] * (3*fps)
