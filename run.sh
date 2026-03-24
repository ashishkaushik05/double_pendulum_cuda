#!/bin/bash

# Exit if any command fails
set -e

echo "Building the Double Pendulum CUDA Phase Space Visualizer..."
make

echo ""
echo "Simulation built successfully. Let's configure the live visualization:"
echo ""

read -p "Enter resolution (square width/height) (default: 1024): " RES
RES=${RES:-1024}

read -p "Enter simulation total time in seconds (e.g.,30-40) (default: 40): " TIME
TIME=${TIME:-40}

read -p "Enter RK4 steps per frame (controls animation speed) (default: 50): " STEPS
STEPS=${STEPS:-50}

echo ""
echo "Running constraint: ${RES}x${RES} pixels, target time: ${TIME}s, stepping ${STEPS}/frame."
echo "Use the 'S' key in the application window to save a PNG, 'SPACE' to pause, and 'ESC' to exit."

./pendulum_sim --width "$RES" --height "$RES" --time "$TIME" --steps "$STEPS"
