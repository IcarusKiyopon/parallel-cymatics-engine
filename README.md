Markdown
# 2D Free-Surface Wave Simulation in C

An interactive, real-time 2D fluid solver built from scratch in pure C. This engine implements an explicit finite-difference scheme to simulate wave propagation and parametric instabilities (Faraday waves) in a closed container. 

It features **OpenMP multi-threading** for high-performance physics calculations and a **Blinn-Phong shading model** for high-fidelity 3D liquid rendering using **raylib**.

## Core Features
* **Discrete 5-Point Stencil:** Evaluates spatial Laplacians to drive wave kinetics.
* **Nonlinear Energy Constraints:** Employs a cubic damping term to model stable wavefront collisions.
* **Closed Boundaries:** Enforces rigid Neumann boundary conditions for perfect wave reflection.
* **OpenMP Parallelization:** Multi-threaded physics and rendering loops for maximum CPU performance.
* **Interactive Field:** Real-time mouse input allows dynamic perturbation of the fluid surface.

## Prerequisites
* A C compiler (`gcc` or `clang`) with OpenMP support.
* The [raylib](https://www.raylib.com/) library.

## Compilation & Running

### Linux / macOS
```bash
gcc main.c -o water -fopenmp -lraylib -lGL -lm -lpthread -ldl -lrt -lX11
./water
```
###  Windows (MinGW)
```bash
gcc main.c -o water.exe -fopenmp -lraylib -lopengl32 -lgdi32 -lwinmm water.exe
```
### Controls
Mouse Drag: Disturb the fluid surface manually.

Arrow Up / Down: Modulate driving frequency dynamically.

Arrow Left / Right: Adjust forcing amplitude.

