# Double Pendulum CUDA Phase Space Visualizer

## Gallery
Here is a showcase of the phase space fractal evolving over time during the live simulation:

<p>
  <img src="screenshots/Screenshot%20from%202026-03-24%2022-24-47.png" width="48%" />
  <img src="screenshots/Screenshot%20from%202026-03-24%2022-24-54.png" width="48%" />
  <img src="screenshots/Screenshot%20from%202026-03-24%2022-25-00.png" width="48%" />
  <img src="screenshots/Screenshot%20from%202026-03-24%2022-25-08.png" width="48%" />
  <img src="screenshots/Screenshot%20from%202026-03-24%2022-25-19.png" width="48%" />
  <img src="screenshots/Screenshot%20from%202026-03-24%2022-25-47.png" width="48%" />
</p>

A high-performance, real-time GPU-accelerated simulation that visualizes the chaotic phase space of a double pendulum. It tracks the motion of millions of pendulums starting from unique initial conditions $(\theta_1, \theta_2)$ and renders their state directly to the screen using precise, zero-copy CUDA-to-OpenGL interoperability.

## Features
- **GPU Acceleration**: A custom CUDA physics kernel integrating equations of motion simultaneously for millions of pendulums using an RK4 solver.
- **Flawless Visuals**: Perfect square phase-space projection bounded by $([-pi, pi], [-pi, pi])$ ensuring no distortion.
- **Zero-Copy Rendering**: Computed color states are flushed directly to OpenGL Pixel Buffer Objects (PBOs), bypassing expensive CPU-GPU memory copies.
- **Live Animation Bounds**: Configurable simulation limits allow you to watch the fractal evolve safely without devolving instantly into noise.
- **Interactive Inspector**: Left-click anywhere on the fractal while running to peek directly into VRAM and see exact initial vs. live angles/velocities for that specific pendulum!
- **Interactive Controls**:
  - `SPACE` - Pause / Resume simulation
  - `S` - Snapshot the current frame to PNG (`output.png`)
  - `ESC` - Exit visually

## Requirements
To compile and run this project, you need an NVIDIA GPU and the proprietary NVIDIA drivers installed.
* `nvidia-cuda-toolkit` (nvcc compiler)
* `libsdl2-dev` (SDL2 for windowing and input loop)
* `libglew-dev` (GLEW for modern OpenGL extension wrangling)
* `libgl1-mesa-dev` (OpenGL headers)

## Quick Start
You can compile the project and jump straight into an interactive prompt by running:
```bash
./run.sh
```
This wrapper script automatically compiles the CUDA sources and prompts for:
1. Window Resolution
2. Target simulation time limit
3. Stepping speed / Frame rate

### Command-Line Arguments
For headless setups or raw terminal execution:
```bash
make
./pendulum_sim --width 1024 --height 1024 --time 40 --steps 50 --dt 0.01 --l1 1.0 --l2 1.0 --m1 1.0 --m2 1.0
```

---

*This was completely vibe coded.*
