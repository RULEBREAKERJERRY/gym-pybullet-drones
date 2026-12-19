"""Tracking criteria shared by live evaluation, saved results and replays."""

# The course records eight seconds at 30 Hz, excluding the reset sample.
TRACKING_HZ = 30
TRACKING_STEPS = 8 * TRACKING_HZ
TRACKING_TOLERANCE_CM = 10.0


def mean_after_2s_cm(distances_m, ctrl_freq=TRACKING_HZ):
    """Mean 3D distance over (2 s, 8 s] for one or more right-endpoint traces."""
    return 100 * distances_m[..., 2 * ctrl_freq :].mean(axis=-1)


def tracking_success(failed, steps, after_2s_cm, *, horizon=TRACKING_STEPS):
    """A held position after early termination can never qualify as tracking."""
    return not failed and steps == horizon and 0 <= after_2s_cm <= TRACKING_TOLERANCE_CM
