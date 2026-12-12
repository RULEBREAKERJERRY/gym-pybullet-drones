#!/usr/bin/env bash
set -euo pipefail
output=${1:-results/hover_benchmark}
python -m gym_pybullet_drones.examples.hover_train --output "$output"
python -m gym_pybullet_drones.examples.hover_evaluate --output "$output"
python -m gym_pybullet_drones.examples.hover_plot --output "$output"
