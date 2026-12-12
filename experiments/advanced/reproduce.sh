#!/usr/bin/env bash
set -euo pipefail
output=${1:-results/advanced_flight}
python -m gym_pybullet_drones.examples.advanced.train --output "$output"
python -m gym_pybullet_drones.examples.advanced.evaluate --output "$output"
python -m gym_pybullet_drones.examples.advanced.plot --output "$output"
