import numpy as np
import pytest

from gym_pybullet_drones.examples.hover_benchmark import BenchmarkHover, evaluate


@pytest.fixture
def env():
    aviary = BenchmarkHover()
    try:
        yield aviary
    finally:
        aviary.close()


def test_reset_reward_and_hold_duration(env):
    first, _ = env.reset(seed=12)
    second, _ = env.reset(seed=12)
    np.testing.assert_array_equal(first, second)
    offset = np.zeros(12)
    offset[[2, 5, 6]] = [.2, -.1, .05]
    obs, _ = env.reset(options={"offset": offset})
    assert obs[0, 10] == pytest.approx(.05)
    assert env._computeReward() == pytest.approx(-.05)

    env.reset(options={"offset": np.zeros(12)})
    horizon = env.EPISODE_LEN_SEC * env.CTRL_FREQ
    rpm = np.full((1, 4), env.HOVER_RPM)
    for step in range(1, horizon + 1):
        _, reward, failed, timed_out, _ = env.step(rpm)
        assert reward == pytest.approx(0, abs=1e-12)
        assert not failed
        assert timed_out == (step == horizon)


def test_failed_flight_has_no_steady_state(env):
    row, = evaluate(env, np.zeros((4, 12)), [10000])
    assert row["failed"] and not row["stable"]
    assert np.isnan(row["height_rmse_m"])
    assert row["score"] < row["raw_return"]
