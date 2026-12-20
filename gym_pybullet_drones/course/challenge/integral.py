"""Bounded position-error integral for a frozen motor policy."""
import numpy as np


class IntegralPolicy:
    def __init__(self, policy, ctrl_freq, gain=0.6):
        self.policy = policy
        self.delay = round(1.5 * ctrl_freq)
        self.scale = gain / ctrl_freq
        self.reset()

    def reset(self):
        self.steps = 0
        self.offset = np.zeros(3)

    def predict(self, obs, deterministic=True):
        # Skip the approach transient. Only the actor sees the corrected position.
        if self.steps >= self.delay:
            self.offset = np.clip(self.offset + self.scale * obs[:3], -0.18, 0.18)
        self.steps += 1
        corrected = obs.copy()
        corrected[:3] += self.offset
        return self.policy.predict(corrected, deterministic=deterministic)
