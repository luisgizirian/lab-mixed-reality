# GPU Boids (Terminal ASCII Edition)

High-performance CUDA-accelerated Boids (flocking) simulation with an ANSI / ASCII terminal renderer. It supports either a straightforward O(N^2) neighbor search or an accelerated uniform grid spatial partition for large flocks. Designed & scaffolded automatically with GitHub Copilot from a single high-level prompt, then lightly refined.

---

## ✨ Highlights
- Pure CUDA physics kernels (C++17 host code)
- Optional uniform grid neighbor culling (toggle at runtime)
- Smooth ANSI terminal visualization (cursor reuse & basic color)
- Configurable: boid count, terminal resolution, FPS cap, grid toggle
- Wrap-around (toroidal) world
- Fast math enabled for extra throughput
- Clean CMake build targeting modern NVIDIA (Ampere+) GPUs

---

## ⚠️ Disclaimer / Validation Status
This project is an educational prototype. While it visually demonstrates flocking behavior, the physical / behavioral correctness of the implementation has **not** been formally validated. Expect discrepancies versus canonical Reynolds Boids or academically tuned flock simulations.

Known / potential caveats:
- Parameter heuristics (radii, weights, maxSpeed/Force) were chosen ad‑hoc for stability, not rigor.
- Uniform grid neighbor search logic not yet stress-tested for extreme densities or boundary edge cases.
- No deterministic reproducibility guarantee (thread scheduling + floating point order of operations + RNG seeding simplicity).
- Separation / alignment / cohesion forces are applied in a simplified manner and may not conserve any physical analog.
- Large boid counts may expose numerical artifacts (e.g., jitter, clumping) that haven’t been profiled deeply.

If you rely on exact behavioral metrics (e.g., emergent pattern analysis, academic benchmarking), treat this code as a starting point and perform your own validation / instrumentation first.

Contributions improving correctness testing (unit tests, invariant checks, deterministic modes) are very welcome.

---

## 🚀 Quick Start
Dependencies: CUDA Toolkit (nvcc), CMake ≥ 3.18, a C++17 compiler (g++/clang++).

```bash
git clone <this-repo-url> gpu-boids
cd gpu-boids
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DUSE_UNIFORM_GRID=ON ..
cmake --build . -j
./gpu_boids --boids 2000 --width 160 --height 48 --fps 60
```

Architecture override (default `sm_86` / Ampere):
```bash
cmake -DCUDA_ARCH=89 ..   # adjust for your GPU (e.g., 90 for Hopper where supported)
```

---

## 🧪 Command-Line Options
```
--boids N        Number of boids (default 1000)
--no-grid        Disable uniform grid (use naive O(N^2))
--width W        Terminal render width (chars)
--height H       Terminal render height (rows)
--frames N       Run exactly N frames then exit (default: infinite)
--fps N          Target frame rate cap (default 60)
--version        Print version and exit (after added in roadmap)
```
Quit anytime with Ctrl+C (cursor visibility is restored).

---

## 📁 Project Layout
```
include/boids.cuh        Public simulation interface & params
src/boids.cu             CUDA kernels + grid build (Thrust)
src/main.cpp             Terminal loop + CLI
CMakeLists.txt           Build configuration
LICENSE                  MIT License
```

---

## ⚙️ Tuning & Parameters
Edit `BoidParams` in `include/boids.cuh`:
- `perceptionRadius` : how far a boid “sees” neighbors
- `separationRadius` : inner avoidance radius
- Weights: `alignWeight`, `cohesionWeight`, `separationWeight`
- `maxSpeed`, `maxForce` influence motion stability

For very large N (e.g., > 25k), keep grid ON and consider reducing `perceptionRadius`.

---

## 📈 Performance Notes
- Uniform grid cell size ≈ perception radius is a solid heuristic.
- Terminal rendering (CPU) can dominate runtime at huge resolutions; the physics step scales mainly with boid count.
- Disable coloring or lower FPS cap if your terminal struggles.
- Profile with:
	- `nsys profile -o boids_report ./gpu_boids --boids 50000`
	- `nsight-compute ./gpu_boids --boids 50000 --frames 300`
- Build type suggestions:
	- `Release` for demos
	- `RelWithDebInfo` for profiling

---

## 🛠 Implementation Details
- Grid path uses Thrust `sort_by_key` on `(cellIndex, boidIndex)`.
- Cell boundaries computed in a single pass kernel.
- Integration kernel selects grid or naive path at runtime (compile-time guard with `USE_UNIFORM_GRID`).
- Simple LCG-based per-boid velocity seeding.
- Wrap-around logic avoids branching explosion.

---

## 🧭 Roadmap / Ideas
- Directional glyphs based on velocity (`↗`, `↘`, etc.)
- Live param editing via non-blocking stdin
- Frame pacing using adaptive sleep & high-resolution timers
- 3D boids projected to 2D ASCII
- Multi-GPU domain decomposition
- Optional OpenGL / SDL visualization layer

---

## 🤖 Attribution
Initial project scaffolding (kernels, CMake, CLI, renderer) was generated in one iterative session using GitHub Copilot from a single high-level prompt, then refined with minor manual adjustments and documentation polishing.

---

## 🤝 Contributing
PRs welcome: performance tweaks, better rendering, new neighbor data structures, or parameter UIs. Please open an issue to discuss large changes first. (A `CONTRIBUTING.md` file can formalize guidelines.)

---

## 📜 License
This project is released under the MIT License (see `LICENSE`).

---

## ✅ Minimal Example Session
```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DUSE_UNIFORM_GRID=ON ..
cmake --build . -j
./gpu_boids --boids 1500 --width 140 --height 44
```

---

## 🐛 Troubleshooting
| Issue | Hint |
|-------|------|
| Blank screen / messy output | Ensure your terminal supports ANSI, try a different emulator. |
| Poor performance with huge boid counts | Confirm grid mode active (not `--no-grid`); reduce FPS or terminal size. |
| CUDA arch warning | Pass `-DCUDA_ARCH=<sm>` matching `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`. |
| Thrust / sort errors | Verify CUDA Toolkit version ≥ 11.0 and clean build directory. |

---

Happy flocking!
