#!/usr/bin/env bash
set -euo pipefail
output=${1:-results/robust_hover}
python -m gym_pybullet_drones.examples.robust_hover.train --output "$output"
python -m gym_pybullet_drones.examples.robust_hover.evaluate --output "$output"
python -m gym_pybullet_drones.examples.robust_hover.plot --output "$output"
